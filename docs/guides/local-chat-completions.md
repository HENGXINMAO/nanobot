# Call a local nanobot agent from an OpenAI client

Use this adapter when a local application already speaks Chat Completions and needs one text answer at a time. The adapter runs as a separate process. Installing nanobot, starting the gateway or importing the Python SDK never starts a listener.

## Start the adapter

Use a trusted nanobot configuration with a working default model. The adapter reads that file without changing it. The model preset, provider credentials and any fallback models come from the server configuration.

Generate a fresh local secret. For example, this Python command prints a random URL-safe token.

```sh
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Keep it private. Supply it as `NANOBOT_CHAT_TOKEN` to the server and client using your local secret manager. Do not reuse your model provider's API key. The adapter requires 32 to 128 ASCII letters, digits, underscores or hyphens.

Run the following command with the path to your configuration.

```sh
python -m nanobot.sdk.chat_completions --config /path/to/config.json
```

The server listens on `127.0.0.1:8765`. Choose another local port with `--port` if needed. Stop it with Ctrl+C. Starting and stopping this process is the on/off switch.

## Send a request

Point a Chat Completions client at `http://127.0.0.1:8765/v1`. Set the model to the literal alias `nanobot` and send the local token as a bearer credential. For example, in a second terminal with the same secret available to the Python client, run the following script.

```python
import os

from openai import OpenAI

with OpenAI(
    api_key=os.environ["NANOBOT_CHAT_TOKEN"],
    base_url="http://127.0.0.1:8765/v1",
    max_retries=0,
    timeout=130,
) as client:
    reply = client.chat.completions.create(
        model="nanobot",
        messages=[{"role": "user", "content": "Explain why the sky is blue in one sentence."}],
    )
    print(reply.choices[0].message.content)
```

Disable automatic retries when duplicate turns could incur provider charges. Clients that require model discovery, assistant history, system instructions, tools or streaming should use another transport. The [Python SDK](../python-sdk.md) supports sessions and streamed runs.

## HTTP contract

Send uncompressed UTF-8 JSON to `POST /v1/chat/completions`. Send `Authorization: Bearer <local token>` on every request. Do not pass credentials in the URL.

| Field | Accepted value |
| --- | --- |
| `model` | `"nanobot"` |
| `messages` | One object with `role` set to `"user"` and a `content` field |
| `content` inside the message | A string or 1–32 parts of the form `{"type":"text","text":"hello"}`, joined in order without added separators |
| `stream` | Omitted or `false` |
| `n` | Omitted or the integer `1` |

The combined prompt must contain non-whitespace text and fit in 16,384 characters. Slash commands, extra fields and query parameters are rejected. The body limit is 64 KiB, including JSON overhead.

Success returns a `chat.completion` with one assistant message, a unique completion ID, the model alias and `finish_reason` set to `stop`. When available, `usage` reports the SDK's aggregate input, output and total token counts. The total can include provider-reported tokens beyond the visible text.

Errors contain `error.message`, `error.type`, `error.code` and an optional field path in `error.param`.

| HTTP status | What to check |
| --- | --- |
| 400 | Check the field path and remove unsupported options. |
| 401 | Check the server and client have the same local secret. |
| 403 | Use a local application on IPv4 loopback. Browser origins are rejected. |
| 404 or 405 | Check the path and POST method. |
| 408, 413 or 415 | Send the complete uncompressed JSON body within 10 seconds and the size limit. |
| 429 | Four requests are already active, including requests still uploading. Respect `Retry-After`. |
| 502 | The turn failed, produced no answer or attempted a tool call. Check your provider configuration. |
| 504 | The turn exceeded the 120-second deadline. |

## Isolation and deployment

Each request starts an ephemeral SDK turn with a fresh session key and an empty tool registry. The adapter uses a temporary home and workspace, disables MCP connections and Langfuse, and leaves the configured workspace alone. There is no resume token. Repeating a request starts a new turn. Disconnecting cancels the local run. An upstream provider may already have received the prompt and billed for it.

The bearer secret grants access to the configured agent's model budget. Anyone who holds it can send prompts. The adapter has no per-user accounts or spending limits. To rotate the secret, stop the process, replace the secret in both environments and restart.

This endpoint uses plain HTTP on loopback only. Keep it off shared networks and avoid port forwarding. Remote access would need a separate design with TLS, identity checks, quotas and controls over what can reach the agent. Model providers still see prompts according to the configuration and their own data policies.
