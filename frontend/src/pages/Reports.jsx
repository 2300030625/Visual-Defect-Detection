import { useState } from 'react';
import { getReportUrl } from '../services/api';

export default function Reports() {
  const [id, setId] = useState('');
  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-bold">Reports</h2>
      <input value={id} onChange={e=>setId(e.target.value)} placeholder="Prediction ID" className="border p-2 rounded" />
      <a href={getReportUrl(id)} target="_blank" rel="noreferrer" className="bg-blue-600 text-white px-4 py-2 rounded inline-block">Open PDF</a>
    </div>
  );
}