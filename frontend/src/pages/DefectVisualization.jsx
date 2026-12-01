import { useState } from 'react';
import { getHistoryItem } from '../services/api';

export default function DefectVisualization() {
  const [id, setId] = useState('');
  const [item, setItem] = useState(null);
  const load = async () => {
    const r = await getHistoryItem(id);
    setItem(r.data);
  };
  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-bold">Defect Visualization</h2>
      <div className="flex gap-2">
        <input value={id} onChange={e=>setId(e.target.value)} placeholder="Prediction ID" className="border p-2 rounded flex-1" />
        <button onClick={load} className="bg-blue-600 text-white px-4 py-2 rounded">Load</button>
      </div>
      {item && (
        <div className="grid grid-cols-2 gap-4">
          <div><p>Heatmap</p><img src={`http://127.0.0.1:8000/files/heatmaps/${item.prediction_id}.png`} alt="heatmap" className="border" /></div>
          <div><p>Overlay</p><img src={`http://127.0.0.1:8000/files/overlays/${item.prediction_id}.png`} alt="overlay" className="border" /></div>
        </div>
      )}
    </div>
  );
}