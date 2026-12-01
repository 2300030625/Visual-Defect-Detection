import { useEffect, useState } from 'react';
import { getHealth, getCategories, getModels, getHistory } from '../services/api';

export default function Dashboard() {
  const [health, setHealth] = useState(null);
  const [cats, setCats] = useState([]);
  const [models, setModels] = useState([]);
  const [hist, setHist] = useState([]);
  useEffect(() => {
    getHealth().then(r => setHealth(r.data));
    getCategories().then(r => setCats(r.data.categories));
    getModels().then(r => setModels(r.data.models));
    getHistory().then(r => setHist(r.data.history));
  }, []);
  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-bold">Dashboard</h2>
      <p>Backend: {health ? health.status : '...'}</p>
      <p>Categories: {cats.join(', ')}</p>
      <p>Models: {models.join(', ')}</p>
      <p>Total inspections: {hist.length}</p>
    </div>
  );
}