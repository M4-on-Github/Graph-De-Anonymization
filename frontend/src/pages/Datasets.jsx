import { useState, useEffect } from 'react';
import DescriptionPanel from '../components/DescriptionPanel';
import '../css/networks.css'

function Datasets() {
  const [selectedDataset, setSelectedDataset] = useState(null);

  return (
    <DescriptionPanel></DescriptionPanel>
  )
}

export default Datasets;