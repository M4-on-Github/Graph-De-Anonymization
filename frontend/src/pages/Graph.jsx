import SelectGraph from "../components/SelectGraph";
import SelectMethod from "../components/SelectMethod";
import "../css/graphpage.css"
import { useState } from "react";

function Graph() {
  const [selectedMethod, setSelectedMethod] = useState('');

  return (
    <div className="graph-page">
      <h1>Graph Datasets</h1>

      <div className="graph-selection">
        <SelectGraph />
        <SelectMethod onMethodSelect={setSelectedMethod} />
        <SelectGraph />
      </div>

      {selectedMethod && (
        <div>
          <h2>Selected Method: {selectedMethod}</h2>
        </div>
      )}
    </div>
  );
}
export default Graph;