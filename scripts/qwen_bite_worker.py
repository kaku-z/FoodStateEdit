"""One resident Qwen pipeline per reserved GPU; JSON requests on stdin."""
import contextlib
import json
import sys
import time
import traceback


def main():
    started=time.monotonic()
    with contextlib.redirect_stdout(sys.stderr):
        import probe_mld3_metal_conditioning as backend
        from run_paired_exposure_a0 import runtime, VENDOR, MODEL
        runtime()
        backend.VENDOR=VENDOR;backend.MODELS=MODEL.parent
        pipeline=backend.load_pipeline(resident=True)
        backend.load_pipeline=lambda resident=False:pipeline
        import refine_whole_bite_lift
    print(json.dumps(dict(ready=True,load_seconds=time.monotonic()-started)),flush=True)
    for line in sys.stdin:
        request=json.loads(line);started=time.monotonic()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                sys.argv=['refine_whole_bite_lift.py',*request['args']]
                refine_whole_bite_lift.main()
            result=dict(ok=True,seconds=time.monotonic()-started)
        except Exception:
            result=dict(ok=False,error=traceback.format_exc())
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
