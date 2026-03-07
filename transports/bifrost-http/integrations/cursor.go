package integrations

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"time"

	"github.com/bytedance/sonic"
	bifrost "github.com/maximhq/bifrost/core"
	"github.com/maximhq/bifrost/core/providers/openai"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/maximhq/bifrost/transports/bifrost-http/lib"
	"github.com/valyala/fasthttp"
)

// Chat completion chunk types for Cursor responses
// These lightweight structs produce clean chat completion JSON without the
// extra_fields that BifrostChatResponse would include.

type cursorChatChunk struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []cursorChatChoice `json:"choices"`
	Usage   *cursorUsage       `json:"usage,omitempty"`
}

type cursorChatChoice struct {
	Index        int             `json:"index"`
	Delta        cursorChatDelta `json:"delta"`
	FinishReason *string         `json:"finish_reason"`
}

type cursorChatDelta struct {
	Role      *string               `json:"role,omitempty"`
	Content   *string               `json:"content,omitempty"`
	Reasoning *string               `json:"reasoning,omitempty"`
	ToolCalls []cursorToolCallDelta `json:"tool_calls,omitempty"`
}

type cursorToolCallDelta struct {
	Index    int                    `json:"index"`
	ID       *string                `json:"id,omitempty"`
	Type     *string                `json:"type,omitempty"`
	Function *cursorToolCallFnDelta `json:"function,omitempty"`
}

type cursorToolCallFnDelta struct {
	Name      *string `json:"name,omitempty"`
	Arguments *string `json:"arguments,omitempty"`
}

type cursorUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// Non-streaming chat completion types

type cursorChatCompletion struct {
	ID      string                       `json:"id"`
	Object  string                       `json:"object"`
	Created int64                        `json:"created"`
	Model   string                       `json:"model"`
	Choices []cursorChatCompletionChoice `json:"choices"`
	Usage   *cursorUsage                 `json:"usage,omitempty"`
}

type cursorChatCompletionChoice struct {
	Index        int                         `json:"index"`
	Message      cursorChatCompletionMessage `json:"message"`
	FinishReason string                      `json:"finish_reason"`
}

type cursorChatCompletionMessage struct {
	Role      string           `json:"role"`
	Content   string           `json:"content"`
	ToolCalls []cursorToolCall `json:"tool_calls,omitempty"`
}

type cursorToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function cursorToolCallFn `json:"function"`
}

type cursorToolCallFn struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// Converter helpers

// cursorChunkID builds a deterministic chunk ID from the response extra fields.
func cursorChunkID(extras *schemas.BifrostResponseExtraFields) string {
	return "chatcmpl-bifrost-" + strconv.Itoa(extras.ChunkIndex)
}

// cursorModel returns the best model name available from extra fields.
func cursorModel(extras *schemas.BifrostResponseExtraFields) string {
	if extras.ModelDeployment != "" {
		return extras.ModelDeployment
	}
	return extras.ModelRequested
}

// convertResponsesStreamToChatChunk maps a Responses API stream event to a
// chat completion chunk. Returns ("", nil, nil) for events that should be skipped.
func convertResponsesStreamToChatChunk(resp *schemas.BifrostResponsesStreamResponse) (string, interface{}, error) {
	switch resp.Type {
	case schemas.ResponsesStreamResponseTypeOutputItemAdded:
		if resp.Item == nil {
			return "", nil, nil
		}
		// Assistant text output item → send role delta
		if resp.Item.Role != nil && *resp.Item.Role == schemas.ResponsesInputMessageRoleAssistant {
			role := "assistant"
			return "", &cursorChatChunk{
				ID:      cursorChunkID(&resp.ExtraFields),
				Object:  "chat.completion.chunk",
				Created: time.Now().Unix(),
				Model:   cursorModel(&resp.ExtraFields),
				Choices: []cursorChatChoice{{
					Index: 0,
					Delta: cursorChatDelta{Role: &role},
				}},
			}, nil
		}
		// Function call item → send first tool call chunk with id, type, and name
		if resp.Item.Type != nil && *resp.Item.Type == schemas.ResponsesMessageTypeFunctionCall &&
			resp.Item.ResponsesToolMessage != nil {
			fnType := "function"
			toolCallIndex := 0
			if resp.OutputIndex != nil && *resp.OutputIndex > 0 {
				toolCallIndex = *resp.OutputIndex - 1
			}
			tc := cursorToolCallDelta{
				Index:    toolCallIndex,
				ID:       resp.Item.CallID,
				Type:     &fnType,
				Function: &cursorToolCallFnDelta{Name: resp.Item.Name},
			}
			return "", &cursorChatChunk{
				ID:      cursorChunkID(&resp.ExtraFields),
				Object:  "chat.completion.chunk",
				Created: time.Now().Unix(),
				Model:   cursorModel(&resp.ExtraFields),
				Choices: []cursorChatChoice{{
					Index: 0,
					Delta: cursorChatDelta{ToolCalls: []cursorToolCallDelta{tc}},
				}},
			}, nil
		}
		return "", nil, nil

	case schemas.ResponsesStreamResponseTypeFunctionCallArgumentsDelta:
		if resp.Delta == nil {
			return "", nil, nil
		}
		toolCallIndex := 0
		if resp.OutputIndex != nil && *resp.OutputIndex > 0 {
			toolCallIndex = *resp.OutputIndex - 1
		}
		tc := cursorToolCallDelta{
			Index:    toolCallIndex,
			Function: &cursorToolCallFnDelta{Arguments: resp.Delta},
		}
		return "", &cursorChatChunk{
			ID:      cursorChunkID(&resp.ExtraFields),
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   cursorModel(&resp.ExtraFields),
			Choices: []cursorChatChoice{{
				Index: 0,
				Delta: cursorChatDelta{ToolCalls: []cursorToolCallDelta{tc}},
			}},
		}, nil

	case schemas.ResponsesStreamResponseTypeOutputTextDelta:
		if resp.Delta == nil {
			return "", nil, nil
		}
		return "", &cursorChatChunk{
			ID:      cursorChunkID(&resp.ExtraFields),
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   cursorModel(&resp.ExtraFields),
			Choices: []cursorChatChoice{{
				Index: 0,
				Delta: cursorChatDelta{Content: resp.Delta},
			}},
		}, nil

	case schemas.ResponsesStreamResponseTypeReasoningSummaryTextDelta:
		if resp.Delta == nil {
			return "", nil, nil
		}
		return "", &cursorChatChunk{
			ID:      cursorChunkID(&resp.ExtraFields),
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   cursorModel(&resp.ExtraFields),
			Choices: []cursorChatChoice{{
				Index: 0,
				Delta: cursorChatDelta{Reasoning: resp.Delta},
			}},
		}, nil

	case schemas.ResponsesStreamResponseTypeRefusalDelta:
		// Map refusal to content so Cursor can display it
		if resp.Refusal == nil {
			return "", nil, nil
		}
		return "", &cursorChatChunk{
			ID:      cursorChunkID(&resp.ExtraFields),
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   cursorModel(&resp.ExtraFields),
			Choices: []cursorChatChoice{{
				Index: 0,
				Delta: cursorChatDelta{Content: resp.Refusal},
			}},
		}, nil

	case schemas.ResponsesStreamResponseTypeCompleted:
		finishReason := "stop"
		// If the response contains function call items, use "tool_calls" finish reason
		if resp.Response != nil {
			for _, item := range resp.Response.Output {
				if item.Type != nil && *item.Type == schemas.ResponsesMessageTypeFunctionCall {
					finishReason = "tool_calls"
					break
				}
			}
		}
		chunk := &cursorChatChunk{
			ID:      cursorChunkID(&resp.ExtraFields),
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   cursorModel(&resp.ExtraFields),
			Choices: []cursorChatChoice{{
				Index:        0,
				Delta:        cursorChatDelta{},
				FinishReason: &finishReason,
			}},
		}
		// Include usage from the completed response if available
		if resp.Response != nil && resp.Response.Usage != nil {
			chunk.Usage = &cursorUsage{
				PromptTokens:     resp.Response.Usage.InputTokens,
				CompletionTokens: resp.Response.Usage.OutputTokens,
				TotalTokens:      resp.Response.Usage.TotalTokens,
			}
			// Use response ID if available
			if resp.Response.ID != nil {
				chunk.ID = "chatcmpl-" + *resp.Response.ID
			}
		}
		return "", chunk, nil

	case schemas.ResponsesStreamResponseTypeFailed:
		finishReason := "stop"
		return "", &cursorChatChunk{
			ID:      cursorChunkID(&resp.ExtraFields),
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   cursorModel(&resp.ExtraFields),
			Choices: []cursorChatChoice{{
				Index:        0,
				Delta:        cursorChatDelta{},
				FinishReason: &finishReason,
			}},
		}, nil

	default:
		// Skip all other Responses API events (created, in_progress, content part events, etc.)
		return "", nil, nil
	}
}

// convertResponsesResponseToChatCompletion converts a non-streaming Responses API
// response to a chat completion response object.
func convertResponsesResponseToChatCompletion(resp *schemas.BifrostResponsesResponse) *cursorChatCompletion {
	// Extract text content and tool calls from output messages
	var sb strings.Builder
	var toolCalls []cursorToolCall
	finishReason := "stop"

	for _, msg := range resp.Output {
		// Function call items
		if msg.Type != nil && *msg.Type == schemas.ResponsesMessageTypeFunctionCall && msg.ResponsesToolMessage != nil {
			callID := ""
			if msg.CallID != nil {
				callID = *msg.CallID
			}
			name := ""
			if msg.Name != nil {
				name = *msg.Name
			}
			args := ""
			if msg.Arguments != nil {
				args = *msg.Arguments
			}
			toolCalls = append(toolCalls, cursorToolCall{
				ID:   callID,
				Type: "function",
				Function: cursorToolCallFn{
					Name:      name,
					Arguments: args,
				},
			})
			finishReason = "tool_calls"
			continue
		}
		// Text content
		if msg.Content == nil {
			continue
		}
		for _, block := range msg.Content.ContentBlocks {
			if block.Type == schemas.ResponsesOutputMessageContentTypeText && block.Text != nil {
				sb.WriteString(*block.Text)
			}
		}
	}
	content := sb.String()

	id := "chatcmpl-bifrost"
	if resp.ID != nil {
		id = "chatcmpl-" + *resp.ID
	}

	message := cursorChatCompletionMessage{
		Role:    "assistant",
		Content: content,
	}
	if len(toolCalls) > 0 {
		message.ToolCalls = toolCalls
	}

	result := &cursorChatCompletion{
		ID:      id,
		Object:  "chat.completion",
		Created: int64(resp.CreatedAt),
		Model:   resp.Model,
		Choices: []cursorChatCompletionChoice{{
			Index:        0,
			Message:      message,
			FinishReason: finishReason,
		}},
	}

	if resp.Usage != nil {
		result.Usage = &cursorUsage{
			PromptTokens:     resp.Usage.InputTokens,
			CompletionTokens: resp.Usage.OutputTokens,
			TotalTokens:      resp.Usage.TotalTokens,
		}
	}

	return result
}

// Cursor raw tool type
// cursorRawTool represents the tool format Cursor actually sends:
//
//	{"name":"Shell","description":"...","input_schema":{"type":"object",...}}
//
// This is neither Responses API format (which requires a "type" field) nor
// Chat Completions format (which wraps in {"type":"function","function":{...}}).
type cursorRawTool struct {
	Name        string                          `json:"name"`
	Description string                          `json:"description"`
	InputSchema *schemas.ToolFunctionParameters `json:"input_schema,omitempty"`
}

// Cursor request parsing
// cursorRequestParser handles Cursor's hybrid request format where input uses
// Responses API format but tools may use chat completions format
// ({"type":"function","function":{"name":"...","parameters":{...}}}).
//
// This is used as a RequestParser on the route config so it is explicitly called
// by the router, avoiding reliance on sonic's UnmarshalJSON dispatch through interface{}.
func cursorRequestParser(ctx *fasthttp.RequestCtx, req interface{}) error {
	cursorReq, ok := req.(*openai.OpenAIResponsesRequest)
	if !ok {
		return errors.New("invalid request type for cursor parser")
	}

	data := ctx.Request.Body()
	if len(data) == 0 {
		return nil
	}

	// Happy path: standard Responses API format (or no tools at all)
	if err := sonic.Unmarshal(data, cursorReq); err == nil {
		// If input is empty, Cursor may have sent "messages" (chat completions key)
		// instead of "input" (Responses API key). Convert messages → input.
		if len(cursorReq.Input.OpenAIResponsesRequestInputArray) == 0 && cursorReq.Input.OpenAIResponsesRequestInputStr == nil {
			cursorConvertMessagesToInput(data, cursorReq)
		}
		normalizeInputContentBlocks(cursorReq)
		return nil
	}

	// Fallback: tools may be in Cursor's flat format (no "type" field, "input_schema"
	// instead of "parameters") which causes ResponsesTool.UnmarshalJSON to fail.
	// Parse all fields except tools using a tools-free struct to avoid triggering
	// ResponsesTool.UnmarshalJSON.
	type responsesParamsNoTools struct {
		Background         *bool                                 `json:"background,omitempty"`
		Conversation       *string                               `json:"conversation,omitempty"`
		Include            []string                              `json:"include,omitempty"`
		Instructions       *string                               `json:"instructions,omitempty"`
		MaxOutputTokens    *int                                  `json:"max_output_tokens,omitempty"`
		MaxToolCalls       *int                                  `json:"max_tool_calls,omitempty"`
		Metadata           *map[string]any                       `json:"metadata,omitempty"`
		ParallelToolCalls  *bool                                 `json:"parallel_tool_calls,omitempty"`
		PreviousResponseID *string                               `json:"previous_response_id,omitempty"`
		PromptCacheKey     *string                               `json:"prompt_cache_key,omitempty"`
		Reasoning          *schemas.ResponsesParametersReasoning `json:"reasoning,omitempty"`
		SafetyIdentifier   *string                               `json:"safety_identifier,omitempty"`
		ServiceTier        *string                               `json:"service_tier,omitempty"`
		StreamOptions      *schemas.ResponsesStreamOptions       `json:"stream_options,omitempty"`
		Store              *bool                                 `json:"store,omitempty"`
		Temperature        *float64                              `json:"temperature,omitempty"`
		Text               *schemas.ResponsesTextConfig          `json:"text,omitempty"`
		TopLogProbs        *int                                  `json:"top_logprobs,omitempty"`
		TopP               *float64                              `json:"top_p,omitempty"`
		ToolChoice         *schemas.ResponsesToolChoice          `json:"tool_choice,omitempty"`
		Truncation         *string                               `json:"truncation,omitempty"`
		User               *string                               `json:"user,omitempty"`
	}
	var base struct {
		Model     string                             `json:"model"`
		Input     openai.OpenAIResponsesRequestInput `json:"input"`
		Stream    *bool                              `json:"stream,omitempty"`
		Fallbacks []string                           `json:"fallbacks,omitempty"`
		responsesParamsNoTools
	}
	if err := sonic.Unmarshal(data, &base); err != nil {
		return err
	}

	cursorReq.Model = base.Model
	cursorReq.Input = base.Input
	cursorReq.Stream = base.Stream
	cursorReq.Fallbacks = base.Fallbacks
	cursorReq.ResponsesParameters = schemas.ResponsesParameters{
		Background:         base.Background,
		Conversation:       base.Conversation,
		Include:            base.Include,
		Instructions:       base.Instructions,
		MaxOutputTokens:    base.MaxOutputTokens,
		MaxToolCalls:       base.MaxToolCalls,
		Metadata:           base.Metadata,
		ParallelToolCalls:  base.ParallelToolCalls,
		PreviousResponseID: base.PreviousResponseID,
		PromptCacheKey:     base.PromptCacheKey,
		Reasoning:          base.Reasoning,
		SafetyIdentifier:   base.SafetyIdentifier,
		ServiceTier:        base.ServiceTier,
		StreamOptions:      base.StreamOptions,
		Store:              base.Store,
		Temperature:        base.Temperature,
		Text:               base.Text,
		TopLogProbs:        base.TopLogProbs,
		TopP:               base.TopP,
		ToolChoice:         base.ToolChoice,
		Truncation:         base.Truncation,
		User:               base.User,
	}

	// If input is empty, Cursor may have sent "messages" instead of "input"
	if len(cursorReq.Input.OpenAIResponsesRequestInputArray) == 0 && cursorReq.Input.OpenAIResponsesRequestInputStr == nil {
		cursorConvertMessagesToInput(data, cursorReq)
	}

	normalizeInputContentBlocks(cursorReq)

	// Parse tools from Cursor's flat format:
	//   {"name":"Shell","description":"...","input_schema":{"type":"object","properties":{...},"required":[...]}}
	// This differs from both Responses API format (has "type" field) and Chat Completions format
	// (wraps in {"type":"function","function":{...}}). Cursor uses "input_schema" instead of "parameters".
	var toolsWrapper struct {
		Tools []cursorRawTool `json:"tools"`
	}
	if err := sonic.Unmarshal(data, &toolsWrapper); err != nil {
		return err
	}
	for i := range toolsWrapper.Tools {
		t := &toolsWrapper.Tools[i]
		name := t.Name
		desc := t.Description
		cursorReq.ResponsesParameters.Tools = append(cursorReq.ResponsesParameters.Tools, schemas.ResponsesTool{
			Type:        schemas.ResponsesToolTypeFunction,
			Name:        &name,
			Description: &desc,
			ResponsesToolFunction: &schemas.ResponsesToolFunction{
				Parameters: t.InputSchema,
			},
		})
	}

	return nil
}

// normalizeInputContentBlocks ensures all input messages have ContentBlocks instead of
// ContentStr. Some providers (e.g. Anthropic) require content as an array of content blocks,
// but Cursor may send content as a plain string. This must run after all parsing paths.
func normalizeInputContentBlocks(req *openai.OpenAIResponsesRequest) {
	for i := range req.Input.OpenAIResponsesRequestInputArray {
		msg := &req.Input.OpenAIResponsesRequestInputArray[i]
		if msg.Content != nil && msg.Content.ContentStr != nil {
			text := msg.Content.ContentStr
			blockType := schemas.ResponsesInputMessageContentBlockTypeText
			if msg.Role != nil && *msg.Role == schemas.ResponsesInputMessageRoleAssistant {
				blockType = schemas.ResponsesOutputMessageContentTypeText
			}
			msg.Content = &schemas.ResponsesMessageContent{
				ContentBlocks: []schemas.ResponsesMessageContentBlock{{
					Type: blockType,
					Text: text,
				}},
			}
		}
	}
}

// normalizeBifrostInputContentBlocks ensures all input messages in a BifrostResponsesRequest
// have ContentBlocks instead of ContentStr. This is a defense-in-depth normalization that runs
// AFTER ToBifrostResponsesRequest, which can re-introduce ContentStr when the input is a string.
func normalizeBifrostInputContentBlocks(req *schemas.BifrostResponsesRequest) {
	if req == nil {
		return
	}
	for i := range req.Input {
		msg := &req.Input[i]
		// Normalize message content: ContentStr → ContentBlocks
		if msg.Content != nil && msg.Content.ContentStr != nil {
			text := msg.Content.ContentStr
			blockType := schemas.ResponsesInputMessageContentBlockTypeText
			if msg.Role != nil && *msg.Role == schemas.ResponsesInputMessageRoleAssistant {
				blockType = schemas.ResponsesOutputMessageContentTypeText
			}
			msg.Content = &schemas.ResponsesMessageContent{
				ContentBlocks: []schemas.ResponsesMessageContentBlock{{
					Type: blockType,
					Text: text,
				}},
			}
		}
		// Normalize tool output: ResponsesToolCallOutputStr → ResponsesFunctionToolCallOutputBlocks
		if msg.ResponsesToolMessage != nil && msg.ResponsesToolMessage.Output != nil &&
			msg.ResponsesToolMessage.Output.ResponsesToolCallOutputStr != nil &&
			msg.ResponsesToolMessage.Output.ResponsesFunctionToolCallOutputBlocks == nil {
			text := msg.ResponsesToolMessage.Output.ResponsesToolCallOutputStr
			msg.ResponsesToolMessage.Output.ResponsesFunctionToolCallOutputBlocks = []schemas.ResponsesMessageContentBlock{{
				Type: schemas.ResponsesInputMessageContentBlockTypeText,
				Text: text,
			}}
			msg.ResponsesToolMessage.Output.ResponsesToolCallOutputStr = nil
		}
	}
}

// cursorConvertMessagesToInput handles Cursor's use of "messages" (chat completions key)
// instead of "input" (Responses API key). It parses chat completions messages and converts
// them to Responses API input format using ChatMessage.ToResponsesMessages().
func cursorConvertMessagesToInput(data []byte, cursorReq *openai.OpenAIResponsesRequest) {
	var messagesWrapper struct {
		Messages []schemas.ChatMessage `json:"messages"`
	}
	if err := sonic.Unmarshal(data, &messagesWrapper); err != nil || len(messagesWrapper.Messages) == 0 {
		return
	}
	var allInput []schemas.ResponsesMessage
	for i := range messagesWrapper.Messages {
		allInput = append(allInput, messagesWrapper.Messages[i].ToResponsesMessages()...)
	}
	// Normalize ContentStr → ContentBlocks for all messages.
	// ToResponsesMessages() produces ContentStr (string) for user/system/developer messages,
	// but some providers (e.g. Anthropic) require content as an array of content blocks.
	for i := range allInput {
		if allInput[i].Content != nil && allInput[i].Content.ContentStr != nil {
			text := allInput[i].Content.ContentStr
			allInput[i].Content = &schemas.ResponsesMessageContent{
				ContentBlocks: []schemas.ResponsesMessageContentBlock{{
					Type: schemas.ResponsesInputMessageContentBlockTypeText,
					Text: text,
				}},
			}
		}
	}
	cursorReq.Input = openai.OpenAIResponsesRequestInput{
		OpenAIResponsesRequestInputArray: allInput,
	}
}

// CursorRouter holds route registrations for Cursor IDE endpoints.
// Cursor sends hybrid payloads using the OpenAI Responses API format
// (input field with input_text content blocks) to chat completions endpoints.
// This router routes /cursor/v1/chat/completions through the Responses API pipeline
// while converting responses back to chat completions format that Cursor expects.
type CursorRouter struct {
	*GenericRouter
}

// CreateCursorChatCompletionsRouteConfigs creates route configs for Cursor's chat completions endpoint.
// It parses requests as OpenAI Responses API format since Cursor's payload is valid Responses API format,
// but converts responses back to chat completions format (choices/delta/content).
func CreateCursorChatCompletionsRouteConfigs(pathPrefix string, handlerStore lib.HandlerStore) []RouteConfig {
	routes := []RouteConfig{}

	for _, path := range []string{
		"/v1/chat/completions",
		"/chat/completions",
	} {
		routes = append(routes, RouteConfig{
			Type:   RouteConfigTypeOpenAI,
			Path:   pathPrefix + path,
			Method: "POST",
			GetHTTPRequestType: func(ctx *fasthttp.RequestCtx) schemas.RequestType {
				return schemas.ResponsesRequest
			},
			GetRequestTypeInstance: func(ctx context.Context) interface{} {
				return &openai.OpenAIResponsesRequest{}
			},
			RequestParser: cursorRequestParser,
			RequestConverter: func(ctx *schemas.BifrostContext, req interface{}) (*schemas.BifrostRequest, error) {
				if openaiReq, ok := req.(*openai.OpenAIResponsesRequest); ok {
					bifrostReq := openaiReq.ToBifrostResponsesRequest(ctx)
					normalizeBifrostInputContentBlocks(bifrostReq)
					return &schemas.BifrostRequest{
						ResponsesRequest: bifrostReq,
					}, nil
				}
				return nil, errors.New("invalid request type")
			},
			ResponsesResponseConverter: func(ctx *schemas.BifrostContext, resp *schemas.BifrostResponsesResponse) (interface{}, error) {
				// Always convert to chat completion format — never pass through raw response
				// because it would be in Responses API format
				return convertResponsesResponseToChatCompletion(resp), nil
			},
			ErrorConverter: func(ctx *schemas.BifrostContext, err *schemas.BifrostError) interface{} {
				return err
			},
			StreamConfig: &StreamConfig{
				ResponsesStreamResponseConverter: func(ctx *schemas.BifrostContext, resp *schemas.BifrostResponsesStreamResponse) (string, interface{}, error) {
					// Convert Responses API stream events to chat completion chunks.
					// Always returns "" for eventType so the router writes data-only SSE lines.
					return convertResponsesStreamToChatChunk(resp)
				},
				ErrorConverter: func(ctx *schemas.BifrostContext, err *schemas.BifrostError) interface{} {
					return err
				},
			},
		})
	}

	return routes
}

// NewCursorRouter creates a new CursorRouter with the given bifrost client.
func NewCursorRouter(client *bifrost.Bifrost, handlerStore lib.HandlerStore, logger schemas.Logger) *CursorRouter {
	routes := []RouteConfig{}

	// Custom Responses-based chat completions handler for Cursor's hybrid payloads
	routes = append(routes, CreateCursorChatCompletionsRouteConfigs("/cursor", handlerStore)...)

	// Add OpenAI list models route for /cursor/v1/models
	routes = append(routes, CreateOpenAIListModelsRouteConfigs("/cursor", handlerStore)...)

	// Add Anthropic routes for /cursor/anthropic/...
	routes = append(routes, CreateAnthropicRouteConfigs("/cursor", logger)...)

	// Add Anthropic count tokens route
	routes = append(routes, CreateAnthropicCountTokensRouteConfigs("/cursor", handlerStore)...)

	// Add GenAI routes for /cursor/genai/...
	routes = append(routes, CreateGenAIRouteConfigs("/cursor")...)

	// Add Bedrock routes for /cursor/bedrock/...
	routes = append(routes, CreateBedrockRouteConfigs("/cursor", handlerStore)...)

	// Add Cohere routes for /cursor/cohere/...
	routes = append(routes, CreateCohereRouteConfigs("/cursor")...)

	return &CursorRouter{
		GenericRouter: NewGenericRouter(client, handlerStore, routes, logger),
	}
}
