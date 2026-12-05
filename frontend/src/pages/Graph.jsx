import SelectGraph from "../components/SelectGraph";
import SelectMethod from "../components/SelectMethod";
import "../css/graphpage.css"

function Graph() {
  return (
    <div className="graph-page">
      <h1>Graph Datasets</h1>
      <div className="graph-selection">
        <SelectGraph></SelectGraph>
        <SelectMethod></SelectMethod>
        <SelectGraph></SelectGraph>
      </div>
    </div>
  );
}

export default Graph;