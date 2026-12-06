import argparse 
import json 
from pathlib import Path

PARENT_PATH = Path(__file__).resolve().parent

#  Cytoscape graph objects are formated of this form:
#    1) Node definitions: Single-Nodes in a list
#
#     [{data: {id="nodeID", name="name"}}, {data: {id="nodeID2", name="name"}}, ...
#
#    2) Node-Edge Pairs: Edgepairs. Technically requires source-target form (as in directed)
#     , but instead configure target and source arrows in styles
#    
#    ... {data: {id="nodeID,nodeID2", source="nodeID", target="nodeID2"}}, ... ]
#   NOTE: Notice the id is a "tuple" from one iD to another. Also notice that all nodes and node-edge
#   pairs are kept IN ONE JSON ARRAY


def convert_to_cytojson(file, all_f, verbose, inpath, outpath) -> None:
    INPATH = PARENT_PATH / inpath  # DEFAULT INPATH: raw-datasets/
    OUTPATH = PARENT_PATH / outpath  # DEFAULT OUTPATH: cyto-datasets/


    def dump_to_json(item, identifier):
        print("Attempting to dump to JSON")
        name = Path(item).stem
        extension = Path(item).suffix

        # Check for txt file only. Skip if not txt.
        if extension != ".txt":
            print(f"File type {extension} not supported. Use .txt instead.")
            print("Aborting..")
            return


        # Formulate "Nodes" and "Edges". Nodes must be dumped into JSON first due to CytoScape definitions.
        nodes = set()
        edges = set()
        print("-----------")
        with open(INPATH / item, "r", encoding="utf-8") as file:
            for line in file:
                cleanline = line.rstrip("\n")
                n0, n1 = cleanline.split()
                nodes.update([f"{identifier}{n0}", f"{identifier}{n1}"])  # Add n0 + n1 to set of nodes

                #TODO: Find way to remove duplicates in txt file here. (data cleaning during pipeline)
                edges.add(f"{identifier}{n0},{identifier}{n1}")  # Add n0,n1 edge as tuple string to edges. String will be ID of edge 


        # MOST IMPORTANT PART: Form node/edge in cytoscape form
        graph_data = {
            "nodes": [
                {"data": {"id": x, "label": f"{x}_label", "groupID": identifier}} 
                for x in nodes],
            "edges": [
                {"data": {"id": y, "source": src, "target": dst}}
                for y in edges
                for src, dst in [y.split(",")]
            ]
        }

        # Dump nodes first, then dump edges, all to outfile
        outfile = f"{name}_outfile.json"  #OUTFILE name adds distinction
        with open(OUTPATH / outfile, "w", encoding="utf-8") as file:
            json.dump(graph_data, file, indent=2)
            print("Data dumped.")
        


    if all_f and file:
        raise RuntimeError("Cannot specify flags -a all and -f file at same time")

    # Every file. For loop handled here to clean code.
    # Worst Case Complexity: O(n*f), where n is # of files and f is maximum file size in line count

    counter = 0
    for item in INPATH.iterdir():
        identifier = f"U.{counter}."
        dump_to_json(item, identifier)
        counter += 1



    

def parse_flags() -> None:
    print("Refactor Script starting..")
    parser = argparse.ArgumentParser(description="Refactor raw txt edge-node graphs to cyto-readable JSON")

    parser.add_argument("-f", "--file", action="append", help="Refactor only 1 given file")
    parser.add_argument("-v", "--verbose", type=bool, help="Turn on verbose mode for debugging")
    parser.add_argument("-e", "--entrypath", type=str, default="raw-datasets", help="Input directory path")
    parser.add_argument("-o", "--outpath", type=str, default="cyto-datasets", help="Output directory path")
    parser.add_argument("-a", "--all", type=bool, default=False, help="Refactor all datasets in raw-datasets")

    args = parser.parse_args()

    print("Arguments parsed, sending to conversion")
    convert_to_cytojson(
        args.file,
        args.all,
        args.verbose,
        args.entrypath,
        args.outpath
    )

if __name__ == "__main__":
    parse_flags()