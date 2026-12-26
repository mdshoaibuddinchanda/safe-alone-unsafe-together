"""Native Windows execution lock and bounded resource checks."""
import contextlib,hashlib,json,msvcrt,os,time
import psutil
@contextlib.contextmanager
def exclusive_run(root):
    path=root/".main_supervisor.lock"
    with path.open("a+b") as f:
        if f.tell()==0:f.write(b"0");f.flush()
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e:raise RuntimeError("Another main supervisor holds the study lock") from e
        try:yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
class StudyGuard:
    def __init__(self,root,deadline):
        self.root=root;self.deadline=deadline;self.last=0.;self.used=0;self.scans=0
    def __call__(self,force=False):
        now=time.time()
        if force or now-self.last>=60:
            total=0
            for base,dirs,files in os.walk(self.root):
                for name in files:
                    try:total+=os.stat(os.path.join(base,name)).st_size
                    except FileNotFoundError:pass
            self.used=total;self.last=now;self.scans+=1
        free=psutil.disk_usage(str(self.root)).free
        ram=psutil.virtual_memory().available
        # One GB is reserved for writes between scans and an atomic output shard.
        if self.used>149_000_000_000 or free<41_000_000_000 or ram<2_000_000_000 or now>self.deadline:
            raise RuntimeError("Resource limit reached")
        return dict(study_bytes=self.used,free_disk_bytes=free,available_ram_bytes=ram)
def verified_retry_checkpoint(out,message,tries):
    if tries>=3 or not any(s in message for s in ("PermissionError","WinError 32","WinError 33")):
        return False
    try:
        item=json.loads((out/"latest.json").read_text(encoding="utf-8"));p=out/item["path"]
        if p.parent!=out or not p.is_file():return False
        h=hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda:f.read(1048576),b""):h.update(b)
        return h.hexdigest()==item["sha256"]
    except (OSError,ValueError,KeyError,TypeError):return False
