import { useState, useEffect } from 'react';
import DescriptionPanel from '../components/DescriptionPanel';
import '../css/networks.css'

function Datasets() {
  const [selectedGraph, setSelectedGraph] = useState(null);

  return (
    <>
      <div className="info-blurb">
        Examine Networks before graphing them
      </div>
      <DescriptionPanel onGraphSelect={setSelectedGraph}></DescriptionPanel>
    </>
  )
}

export default Datasets;