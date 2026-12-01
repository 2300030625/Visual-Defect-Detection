import { useEffect, useState } from 'react';
import { getHistory, deleteHistory, getReportUrl } from '../services/api';

export default function InspectionHistory() {
  const [items, setItems] = useState([]);
  const load = () => { getHistory().then(r => setItems(r.data.history)); };
  useEffect(() => { load(); }, []);
  return (
    <div>
      <h2 className="text-2xl font-bold mb-4">Inspection History</h2>
      {items.length === 0 && <p>No records.</p>}
      <table className="w-full border">
        <thead><tr className="bg-gray-100"><th>ID</th><th>Time</th><th>Category</th><th>Model</th><th>Score</th><th></th></tr></thead>
        <tbody>
          {items.map(i => (
            <tr key={i.prediction_id} className="border-t">
              <td className="p-2 text-xs">{i.prediction_id}</td>
              <td className="p-2 text-xs">{i.timestamp}</td>
              <td className="p-2">{i.category}</td>
              <td className="p-2">{i.model}</td>
              <td className="p-2">{i.anomaly_score}</td>
              <td className="p-2">
                <a href={getReportUrl(i.prediction_id)} target="_blank" rel="noreferrer" className="text-blue-600 mr-2">Report</a>
                <button onClick={() => { deleteHistory(i.prediction_id).then(load); }} className="text-red-600">Delete</button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}