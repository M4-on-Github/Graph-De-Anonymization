import "../css/selectmethod.css"
import { useState, useEffect } from 'react';

function SelectMethod({ onMethodSelect }) { //onMethodSelect is for sending confirm status to parent page Graph.jsx
  const [methods, setMethods] = useState({});
  const [selectedMethod, setSelectedMethod] = useState('');

  useEffect(() => {
    fetch('http://127.0.0.1:5000/graph-methods.json')
      .then(res => {
        if (!res.ok) {
          throw new Error('Failed to fetch methods');
        }
        return res.json();
      })
      .then(data => {
        console.log("Received methods:", data);
        setMethods(data.methods || {});
      })
      .catch(error => console.error(error));
  }, []);

  return (
    <div className="options-container">
      <select
        className="dropdown-button"
        value={selectedMethod}
        onChange={(e) => {
          setSelectedMethod(e.target.value);
        }}
      >
        <option value="">-- Select a Method --</option>

        {Object.entries(methods).map(([methodName, methodData]) => (
          <option key={methodName} value={methodName}>
            {methodName}
          </option>
        ))}
      </select>

      <div className="description">
        <p>
          {methods?.[selectedMethod]?.description ||
            "No description available."}
        </p>
      </div>

      <button
        className="confirm-button"
        onClick={() => onMethodSelect(selectedMethod)}
        disabled={!selectedMethod}
      >
        Confirm
      </button>
    </div>
  );
}

export default SelectMethod;