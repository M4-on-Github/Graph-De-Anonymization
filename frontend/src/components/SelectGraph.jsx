import '../css/selectgraph.css'
import { useState, useEffect } from 'react';

function SelectGraph( {onGraphSelect} ) {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [selectedFilename, setSelectedFilename] = useState('');

  useEffect(() => {
    fetch('http://127.0.0.1:5000/cyto-datasets')
      .then(res => res.json())
      .then(data => setDatasets(data))
      .catch(console.error);
  }, []);

  const loadDataset = async (filename) => {
    setSelectedFilename(filename);
    setSelectedDataset(null);

    // Notify parent that selection is cleared
    if (!filename) {
      onGraphSelect(null);
      return;
    }

    try {
      const response = await fetch(
        `http://127.0.0.1:5000/cyto-datasets/${encodeURIComponent(filename)}`
      );

      if (!response.ok) throw new Error('Failed to load dataset');

      const data = await response.json();
      setSelectedDataset(data);

      onGraphSelect({
        filename: filename,
        dataset: data
      });

    } catch (error) {
      console.error(error);
    }
  };

  return (
    <div className="graph-container-s">
      {/* Network dropdown */}
      <select
        value={selectedFilename}
        onChange={(e) => loadDataset(e.target.value)}
      >
        <option value="">-- Select a Network --</option>

        {datasets.map(filename => (
          <option key={filename} value={filename}>
            {filename}
          </option>
        ))}
        
      </select>

      {selectedDataset ? (
        <>
          <p>Total Nodes: {selectedDataset.nodes?.length || 0}</p>
          <p>Total Edges: {selectedDataset.edges?.length || 0}</p>
        </>
      ) : (
        <p>Select a network to view its description and statistics.</p>
      )}
    </div>
  );
}

export default SelectGraph;
