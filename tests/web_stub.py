"""A stand-in for the two services behind search_web and read_page, for the tests. It never uses the network.

`Stand` answers as they do, from a folder: `answers.json` says what they know, `requests.jsonl` gets every request. The
tests put it into `engine.web_services.TRANSPORT`. For the tool server of a whole session, a process of its own, this
file is also a script that does the same and then serves:

    python web_stub.py FOLDER --run RUN --instance DIR

Keys of answers.json, all optional:
    search       rows that Tavily finds             videos       rows that TranscriptAPI finds
    pages        {address: text, or a whole row}    transcripts  {video: text}       metadata  {video: fields}
    trouble      {path: [status, or [status, headers], ...]}, given out one by one before anything else
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx2

SEARCH, EXTRACT = "/search", "/extract"
VIDEOS, TRANSCRIPT, METADATA = (f"/api/v2/youtube/{x}" for x in ("search", "transcript", "video/metadata"))
KEYS = {"api.tavily.com": "tvly-made-up-key-0123456789", "transcriptapi.com": "sk_made_up_key_9876543210"}


class Stand:
    def __init__(self, folder: Path, **answers):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        if answers:
            self.know(**answers)

    def know(self, **answers) -> None:
        (self.folder / "answers.json").write_text(json.dumps(answers))

    def requests(self, path: str | None = None) -> list[dict]:
        file = self.folder / "requests.jsonl"
        found = [json.loads(line) for line in file.read_text().splitlines()] if file.is_file() else []
        return [r for r in found if path in (None, r["path"])]

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.answer)

    def answer(self, request: httpx2.Request) -> httpx2.Response:
        path, earlier = request.url.path, self.requests(request.url.path)
        sent = json.loads(request.content) if request.content else dict(request.url.params)
        with open(self.folder / "requests.jsonl", "a") as fh:
            fh.write(json.dumps({"method": request.method, "host": request.url.host, "path": path, "sent": sent}) + "\n")
        key, known = KEYS[request.url.host], json.loads((self.folder / "answers.json").read_text())
        if request.headers.get("Authorization") != f"Bearer {key}":
            return httpx2.Response(401, json={"detail": {"error": "invalid key " + str(request.headers.get("Authorization"))}})
        trouble = known.get("trouble", {}).get(path, [])
        if len(earlier) < len(trouble):
            status, headers = trouble[len(earlier)] if isinstance(trouble[len(earlier)], list) else (trouble[len(earlier)], {})
            # an error that repeats the key, as a careless service could
            return httpx2.Response(status, headers=headers, json={"detail": {"error": f"trouble with {key}"}})
        if path == SEARCH:
            return self._said(results=known.get("search", []), usage={"credits": 1})
        if path == EXTRACT:
            address, = sent["urls"]
            page = known.get("pages", {}).get(address)
            if page is None:
                return self._said(results=[], failed_results=[{"url": address, "error": "failed"}], usage={"credits": 0})
            row = {"url": address, "title": "A page", **(page if isinstance(page, dict) else {"raw_content": page})}
            return self._said(results=[row], failed_results=[], usage={"credits": 0})
        if path == VIDEOS:
            return self._said(results=known.get("videos", []), has_more=False)
        video = sent["video_url"]
        if path == TRANSCRIPT and video in known.get("transcripts", {}):
            return self._said(video_id=video, language="en", transcript=known["transcripts"][video])
        if path == METADATA and video in known.get("metadata", {}):
            return self._said(videoId=video, **known["metadata"][video])
        return httpx2.Response(404, json={"detail": "nothing there", "code": "no_captions"})

    @staticmethod
    def _said(**doc) -> httpx2.Response:
        return httpx2.Response(200, json=doc)


if __name__ == "__main__":
    from engine import web_services
    from engine.agents.toolserver import main

    web_services.TRANSPORT = Stand(Path(sys.argv[1])).transport()
    sys.exit(main(sys.argv[2:]))
