import { useState, useEffect } from 'react';
import { getCategories, getModels, predict } from '../services/api';

export default function ProductInspection() {
  const [cats, setCats] = useState([]);
  const [models, setModels] = useState([]);
  const [category, setCategory] = useState('');
  const [model, setModel] = useState('');
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    getCategories().then(r => { setCats(r.data.categories); setCategory(r.data.categories[0]); });
    getModels().then(r => { setModels(r.data.models); setModel(r.data.models[0]); });
  }, []);

  const onFile = (f) => { setFile(f); setPreview(URL.createObjectURL(f)); };

  const run = async () => {
    if (!file) return;
    setLoading(true); setError(null);
    const fd = new FormData();
    fd.append('category', category);
    fd.append('model', model);
    fd.append('file', file);
    try {
      const r = await predict(fd);
      setResult(r.data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-bold">Product Inspection</h2>
      <div className="flex gap-4">
        <select value={category} onChange={e=>setCategory(e.target.value)} className="border p-2 rounded">
          {cats.map(c => <option key={c} value={c}>{c}</option>)}
        </select>
        <select value={model} onChange={e=>setModel(e.target.value)} className="border p-2 rounded">
          {models.map(m => <option key={m} value={m}>{m}</option>)}
        </select>
      </div>
      <input type="file" accept="image/*" onChange={e=>onFile(e.target.files[0])} />
      {preview && <img src={preview} alt="preview" className="max-w-xs border" />}
      <button onClick={run} disabled={loading} className="bg-blue-600 text-white px-4 py-2 rounded disabled:opacity-50">
        {loading ? 'Running...' : 'Run Inspection'}
      </button>
      {error && <p className="text-red-600">{error}</p>}
      {result && (
        <div className="border p-4 rounded bg-white">
          <p>Prediction ID: {result.prediction_id}</p>
          <p>Category: {result.category}</p>
          <p>Model: {result.model}</p>
          <p>Anomaly Score: {result.anomaly_score}</p>
          <p>Classification: {result.classification}</p>
        </div>
      )}
    </div>
  );
}