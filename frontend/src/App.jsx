import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom';
import Dashboard from './pages/Dashboard';
import ProductInspection from './pages/ProductInspection';
import DefectVisualization from './pages/DefectVisualization';
import InspectionHistory from './pages/InspectionHistory';
import ModelComparison from './pages/ModelComparison';
import Reports from './pages/Reports';

const nav = [
  { to: '/', label: 'Dashboard' },
  { to: '/inspect', label: 'Inspection' },
  { to: '/visualize', label: 'Visualization' },
  { to: '/history', label: 'History' },
  { to: '/compare', label: 'Model Comparison' },
  { to: '/reports', label: 'Reports' },
];

export default function App() {
  return (
    <BrowserRouter>
      <div className="flex min-h-screen bg-gradient-to-br from-slate-100 to-slate-200 text-slate-800">
        <aside className="w-64 bg-gradient-to-b from-slate-900 to-slate-800 text-slate-100 p-6 flex flex-col shadow-xl">
          <h1 className="font-bold text-2xl mb-8 tracking-wide bg-gradient-to-r from-blue-400 to-cyan-300 bg-clip-text text-transparent">Defect QC</h1>
          <nav className="space-y-2 flex-1">
            {nav.map(n => (
              <NavLink key={n.to} to={n.to} className={({isActive}) => `block px-4 py-2.5 rounded-lg text-sm font-medium transition ${isActive ? 'bg-blue-600 text-white shadow-lg' : 'text-slate-300 hover:bg-slate-700/60'}`}>
                {n.label}
              </NavLink>
            ))}
          </nav>
          <p className="text-xs text-slate-500">v1.0 • AI QC</p>
        </aside>
        <main className="flex-1 p-10 overflow-auto">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/inspect" element={<ProductInspection />} />
            <Route path="/visualize" element={<DefectVisualization />} />
            <Route path="/history" element={<InspectionHistory />} />
            <Route path="/compare" element={<ModelComparison />} />
            <Route path="/reports" element={<Reports />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}