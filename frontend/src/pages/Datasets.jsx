import { useState, useEffect } from 'react';
import DescriptionPanel from '../components/DescriptionPanel';
import '../css/networks.css'

function Datasets() {
  const [selectedDataset, setSelectedDataset] = useState(null);

  return (
    <>
      <div className="info-blurb">
        Examine Networks before graphing them
      </div>
      <DescriptionPanel></DescriptionPanel>
    </>
  )
}

export default Datasets;