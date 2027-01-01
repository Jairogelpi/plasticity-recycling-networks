"""Rebuild, replay and independently check INV-64L and INV-70. Run from theory/lean."""
from pathlib import Path
import json
import re
import subprocess as sp
import tempfile

modules = ["TransferObstruction", "ActiveTransfer", "Capacity", "ResidualGate",
           "CertifiedReuse", "Archive", "TransferSystem", "Risk", "ResidualSearch", "Selection", "Anchor", "Lifetime", "Online"]

def main():
    names = []
    for module in modules:
        text = Path("CPRN",module+".lean").read_text(encoding="utf-8")
        ns = re.findall(r"^namespace (\S+)", text, re.M)
        assert len(set(ns)) == 1
        names.extend(ns[0]+"."+decl for decl in re.findall(r"^theorem (\w+)",text,re.M))
    assert names and len(names) == len(set(names))
    sp.run(["lake","build"],check=True)
    env = ["lake","env"]
    for module in modules:
        sp.run(env + ["leanchecker","-v","CPRN."+module],check=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        audit = tmp/"Audit.lean"
        audit.write_text("import CPRN\n"+"".join("#print axioms "+n+"\n" for n in names))
        log = sp.check_output(env + ["lean",str(audit)],text=True)
        for n in names:
            assert "'"+n+"'" in log, n
        assert "sorryAx" not in log and "trustCompiler" not in log
        print(log,flush=True)
        cfg = tmp/"policy.json"
        cfg.write_text(json.dumps(dict(use_stdin=True,num_threads=4,pp_to_stdout=True,pp_declars=[],print_success_message=True,
            stack_size_bytes=134217728, permitted_axioms=["propext","Classical.choice","Quot.sound"],
            unpermitted_axiom_hard_error=True,nat_extension=True,string_extension=True)))
        with sp.Popen(env+["leanexport","CPRN","--",*names],stdout=sp.PIPE) as export:
            sp.run(env+["nanoda_bin",str(cfg)],stdin=export.stdout,check=True)
            if export.wait() != 0:
                raise RuntimeError("leanexport failed")
    print("INV-64L and INV-70 verified declarations:",len(names))

if __name__ == "__main__":
    main()
