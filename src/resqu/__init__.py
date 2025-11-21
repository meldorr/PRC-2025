from .data import FlightSet

def get_last_sub_ver():
    import subprocess

    cmd = r"mc ls --recursive opensky/prc-2025-resourceful-quiver/ | grep '\.parquet$' | grep -oP '(?<=_v)\d+' | sort -n | uniq | tail -n 1"
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)

    result = proc.stdout.strip()
    if result:
        print("last version:", result)
        return int(result)
    else:
        print("no version found; stderr:", proc.stderr.strip())
        return None