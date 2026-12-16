"""Use an existing `bunx cf auth login` session without reading its credentials."""

import asyncio
import json
import os
import signal

from openai.types.chat import ChatCompletion


async def complete(*, messages: list, tools: list, max_tokens: int, model: str,
                   timeout: float, tool_choice: str) -> ChatCompletion:
    if not os.environ.get("CLOUDFLARE_ACCOUNT_ID"):
        raise ValueError("Choose CLOUDFLARE_ACCOUNT_ID from bunx cf auth whoami --json")
    if not model.startswith("@cf/"):
        raise ValueError("bunx cf requires a Workers AI model ID starting with @cf/")
    body = {"messages": messages, "tools": tools, "max_tokens": max_tokens,
            "tool_choice": tool_choice}
    if model == "@cf/zai-org/glm-5.3":
        body["reasoning_effort"] = "low"
    request = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    # Linux limits one argv string to 32 pages. Never silently truncate a message.
    if len(request.encode()) >= 32 * os.sysconf("SC_PAGE_SIZE"):
        raise ValueError("cf --body limit reached; use Workers AI's OpenAI-compatible URL for larger contexts")
    env = {k: v for k, v in os.environ.items() if k in {
        "HOME", "PATH", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "SSL_CERT_FILE",
        "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_PROFILE",
    }}
    proc = await asyncio.create_subprocess_exec(
        "bunx", "cf", "ai", "run", model, "--body", request,
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, env=env, start_new_session=True,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout)
    finally:
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
    if proc.returncode:
        # The CLI can echo the request and account data. Don't log either.
        raise RuntimeError(f"bunx cf ai run exited {proc.returncode}; check cf auth whoami and Workers AI access")
    try:
        return ChatCompletion.model_validate_json(stdout)
    except ValueError:
        raise RuntimeError("Workers AI returned an invalid Chat Completions response") from None
