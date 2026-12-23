"""Create a sketch directory from a trusted generated model bundle, optionally compile locally."""
import argparse,zipfile,subprocess
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("bundle",type=Path);p.add_argument("output",type=Path);p.add_argument("--fqbn",help="Optional installed CLI board core, e.g. arduino:avr:uno");a=p.parse_args()
    if a.output.name!="arduino_example" or a.output.exists():raise ValueError("Choose a fresh directory named arduino_example")
    with zipfile.ZipFile(a.bundle) as z:
        names=["arduino_example.ino","portable_engine.h","model_data.h"]
        if any(z.namelist().count(n)!=1 or z.getinfo(n).file_size>2*1024*1024 for n in names):raise ValueError("Missing/oversize generated source")
        a.output.mkdir(parents=True)
        for n in names:(a.output/n).write_bytes(z.read(n))
    print("Prepared",a.output)
    if a.fqbn:
        subprocess.run(["arduino-cli","compile","--fqbn",a.fqbn,str(a.output)],check=True,timeout=240)
if __name__=="__main__":main()
