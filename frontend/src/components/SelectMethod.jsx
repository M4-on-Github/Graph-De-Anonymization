
import { useState, useEffect } from 'react';

function SelectMethod() {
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
    <div>
      <select
        value={selectedMethod}
        onChange={(e) => {
          console.log("Selected:", e.target.value);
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

      {selectedMethod && methods[selectedMethod] && (
        <div>
          <p>
            {methods[selectedMethod].description}
          </p>
        </div>
      )}
    </div>
  );
}

export default SelectMethod;
