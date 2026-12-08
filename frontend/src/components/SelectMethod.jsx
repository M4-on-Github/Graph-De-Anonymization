import "../css/selectmethod.css"
import { useState, useEffect } from 'react';

function SelectMethod({ onMethodSelect }) {
  const methods = [
    {
      id: 0,
      name: 'Graph as is',
      description: 'Display the graph as is, without applying any additional methods.'
    },
    {
      id: 1,
      name: 'Quickgraph',
      description: 'PLACEHOLDER: Quickgraph method (saves computation). Note implemented'
    }
  ];

  const [selectedMethod, setSelectedMethod] = useState('');

  return (
    <div className="options-container">
      <select
        className="dropdown-button"
        value={selectedMethod}
        onChange={(e) => setSelectedMethod(e.target.value)}
      >
        <option value="">-- Select a Method --</option>

        {methods.map((method) => (
          <option key={method.id} value={method.id}>
            {method.id} - {method.name}
          </option>
        ))}
      </select>

      <div className="description">
        <p>
          {methods.find(
            (method) => method.id === Number(selectedMethod)
          )?.description || 'No description available.'}
        </p>
      </div>

      <button
        className="confirm-button"
        onClick={() => onMethodSelect(Number(selectedMethod))}
        disabled={selectedMethod === ''}
      >
        Confirm
      </button>
    </div>
  );
}

export default SelectMethod;