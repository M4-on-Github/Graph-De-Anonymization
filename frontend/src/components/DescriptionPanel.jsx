
import '../css/networks.css'
import { useState, useEffect } from 'react';

function DescriptionPanel( {onGraphSelect} ) {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [selectedFilename, setSelectedFilename] = useState('');
  const [selectedImage, setSelectedImage] = useState('');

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

      // Remove the JSON extension -> Construct -> Set react element
      const imageName = filename.replace(/_outfile\.json$/i, '.png');
      const imagePath = `/images/${imageName}`;
      console.log(imagePath);
      setSelectedImage(imagePath);


      onGraphSelect({
        filename: filename,
        dataset: data
      });

    } catch (error) {
      console.error(error);
    }
  };

 return (
  <div className="network-page-container">

    {/* LEFT: Network Selection */}
    <div className="network-page-dropdown">
      <h3>Available Networks</h3>

      <select
        value={selectedFilename}
        onChange={(e) => loadDataset(e.target.value)}
        size={Math.min(datasets.length + 1, 10)}
      >
        <option value="">-- Select a Network --</option>

        {datasets.map(filename => (
          <option key={filename} value={filename}>
            {filename}
          </option>
        ))}
      </select>
    </div>

    {/* RIGHT: Selected Network Information */}
    <div className="network-page-graph-dropdown">

      {selectedDataset ? (
        <>
          {/* Basic Statistics */}
          <div className="network-statistics">
            <h3>Basic Statistics</h3>

            <p>Total Nodes: {selectedDataset.nodes?.length || 0}</p>
            <p>Total Edges: {selectedDataset.edges?.length || 0}</p>
          </div>

          {/* Bottom Three-Column Layout */}
          <div className="network-details-grid">

            {/* Network Image */}
            <div className="network-image">

              {selectedImage && (
                <img
                  src={selectedImage}
                  alt={`${selectedFilename} Has no network visulization OR path could not be resolved`}
                  onError={() => console.error("Could not load image.")}
                />
              )}
            </div>

            {/* Nodes */}
            <div className="scroll-panel">
              <h3>Nodes</h3>
              <ul>
                {selectedDataset.nodes?.map((node, index) => (
                  <li key={node.data.id || index}>
                    ID: {node.data.id},
                    Label: {node.data.label},
                    GroupID: {node.data.groupID}
                  </li>
                ))}
              </ul>
            </div>

            {/* Edges */}
            <div className="scroll-panel">
              <h3>Edges</h3>
              <ul>
                {selectedDataset.edges?.map((edge, index) => (
                  <li key={edge.data.id || index}>
                    ID: {edge.data.id},
                    Source: {edge.data.source},
                    Target: {edge.data.target}
                  </li>
                ))}
              </ul>
            </div>

          </div>
        </>
      ) : (
        <p>Select a network to view its description and statistics.</p>
      )}

    </div>
  </div>
 );
}

export default DescriptionPanel;
