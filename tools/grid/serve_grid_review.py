"""Serve the local review page with byte-range support for seeking MP4 videos."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import json
import sys
from urllib.parse import urlsplit
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from localnav.grid_labeling import LabelStore, LabelConflict


class RangeHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
        ".mjs":"text/javascript", ".js":"text/javascript", ".json":"application/json",
        ".jfif":"image/jpeg", ".mp4":"video/mp4"}

    def log_message(self, format, *args):
        pass

    def json_response(self,code,data):
        payload=json.dumps(data,allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        route=urlsplit(self.path).path
        if route=="/api/grid-labeler/health":
            return self.json_response(200,self.server.labels.inventory())
        if route=="/api/grid-labeler/state":
            try:return self.json_response(200,self.server.labels.load())
            except (ValueError,OSError) as e:return self.json_response(409,dict(error=str(e)))
        if route in ("/","/label"):
            self.send_response(302)
            self.send_header("Location","/experiments/grid_20261105/labeler.html")
            self.send_header("Content-Length","0")
            self.end_headers()
            return
        return super().do_GET()

    def do_POST(self):
        if urlsplit(self.path).path!="/api/grid-labeler/labels":
            return self.json_response(404,dict(error="Unknown endpoint"))
        origin=self.headers.get("Origin")
        allowed={f"http://127.0.0.1:{self.server.server_port}",f"http://localhost:{self.server.server_port}"}
        if origin and origin not in allowed:
            return self.json_response(403,dict(error="Only the local labeling page can save labels."))
        try:
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=2*1024*1024:raise ValueError("Invalid label payload size")
            payload=json.loads(self.rfile.read(length))
            result=self.server.labels.save(payload["data"],payload.get("revision"))
            return self.json_response(200,result)
        except LabelConflict as e:return self.json_response(409,dict(error=str(e)))
        except (ValueError,KeyError,TypeError,OSError) as e:return self.json_response(400,dict(error=str(e)))

    def send_head(self):
        self.remaining = None
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            return super().send_head()
        try:
            source = path.open("rb")
        except OSError:
            self.send_error(404, "File not found")
            return None
        size = path.stat().st_size
        start, end, status = 0, size-1, 200
        raw = self.headers.get("Range")
        if raw:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", raw.strip())
            try:
                if not match or not any(match.groups()) or size == 0:
                    raise ValueError()
                lo, hi = match.groups()
                if lo:
                    start = int(lo)
                    end = min(size-1, int(hi)) if hi else size-1
                else:
                    count = int(hi)
                    if count <= 0:raise ValueError()
                    start = max(0, size-count)
                if start >= size or end < start:
                    raise ValueError()
                status = 206
            except ValueError:
                source.close()
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
        self.send_response(status)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(max(0,end-start+1)))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Last-Modified", self.date_time_string(path.stat().st_mtime))
        self.end_headers()
        self.remaining = max(0,end-start+1)
        source.seek(start)
        return source

    def copyfile(self, source, outputfile):
        if self.remaining is None:
            return super().copyfile(source,outputfile)
        left = self.remaining
        try:
            while left > 0:
                block = source.read(min(left,256*1024))
                if not block:break
                outputfile.write(block)
                left -= len(block)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
            pass  # A video player may cancel its old range when the user seeks.


def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--port",type=int,default=8766)
    a=q.parse_args();root=Path(__file__).resolve().parents[2]
    server=create_server(root,a.port)
    print(f"Review: http://127.0.0.1:{a.port}/output/grid_20261105/index.html",flush=True)
    print(f"Label: http://127.0.0.1:{a.port}/label",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


def create_server(root,port):
    labels=LabelStore(root)
    server=ThreadingHTTPServer(("127.0.0.1",port),partial(RangeHandler,directory=str(root)))
    server.labels=labels
    return server


if __name__=="__main__":main()
