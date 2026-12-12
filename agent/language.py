"""Short-lived Jedi LSP client for explicit semantic queries."""

import asyncio
import json
import sys
from pathlib import Path


async def query(root, path, line, column, operation, new_name=""):
    exe = Path(sys.executable).with_name("jedi-language-server")
    proc = await asyncio.create_subprocess_exec(
        str(exe),
        cwd=root,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    async def send(method, params, number=None):
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if number is not None:
            payload["id"] = number
        data = json.dumps(payload).encode()
        proc.stdin.write(f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        await proc.stdin.drain()
        if number is None:
            return
        while True:
            header = (await proc.stdout.readuntil(b"\r\n\r\n")).decode()
            length = int(header.split("Content-Length:")[1].split()[0])
            result = json.loads(await proc.stdout.readexactly(length))
            if result.get("id") == number:
                return result.get("result", result.get("error"))

    try:
        async with asyncio.timeout(15):
            await send(
                "initialize",
                {"processId": None, "rootUri": root.as_uri(), "capabilities": {}},
                1,
            )
            await send("initialized", {})
            doc = {"uri": path.as_uri()}
            await send(
                "textDocument/didOpen",
                {
                    "textDocument": dict(
                        **doc,
                        languageId="python",
                        version=1,
                        text=path.read_text("utf8"),
                    )
                },
            )
            params = {"textDocument": doc, "position": {"line": line - 1, "character": column - 1}}
            if operation == "references":
                params["context"] = {"includeDeclaration": True}
            if operation == "rename":
                params["newName"] = new_name
            return await send("textDocument/" + operation, params, 2)
    finally:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
