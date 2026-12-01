import argparse 
import json 
from pathlib import Path

PARENT_PATH = Path(__file__).resolve().parent

def dump_json() -> None:
    pass

def convert_to_cytojson(file, all_f, verbose, inpath, outpath) -> None:
    INPATH = PARENT_PATH / inpath
    OUTPATH = PARENT_PATH / outpath

    if all_f and file:
        raise RuntimeError("Cannot specify flags -a all and -f file at same time")

    if all_f and not file:
        for item in INPATH.iterdir():
            print(item)

    if file and not all_f:
        pass



    

def parse_flags():
    print("HELLO")
    parser = argparse.ArgumentParser(description="Refactor raw txt edge-node graphs to cyto-readable JSON")

    parser.add_argument("-f", "--file", action="append", help="Refactor only 1 given file")
    parser.add_argument("-a", "--all", type=bool, default=True, help="Refactor all datasets in raw-datasets")
    parser.add_argument("-v", "--verbose", type=bool, help="Turn on verbose mode for debugging")
    parser.add_argument("-i", "--inpath", type=str, default="raw-datasets")
    parser.add_argument("-o", "--outpath", type=str, default="cyto-datasets")
    args = parser.parse_args()

    convert_to_cytojson(args.file, args.all, args.verbose, args.inpath, args.outpath)


if __name__ == "__main__":
    parse_flags()