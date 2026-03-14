import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import {
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid,
  Tooltip as RechartsTooltip, ResponsiveContainer, Cell
} from 'recharts';
import { UploadCloud, Activity, Users, Database, BarChart3, AlertCircle, Download, Cpu, Search, TrendingUp, CheckCircle, XCircle, Info, WifiOff } from 'lucide-react';
import Experience3D from './components/Experience3D';

const API_BASE_URL = 'http://localhost:8000/api';

interface Point {
  id: string;
  cluster: number;
  pc1: number;
  pc2: number;
  age: number;
  income: number;
  spending_score: number;
}

interface Centroid {
  cluster: number;
  pc1: number;
  pc2: number;
}

interface ClusteringResult {
  dataset_name: string;
  k: number;
  silhouette_score: number | null;
  explained_variance: number[];
  points: Point[];
  centroids: Centroid[];
}

interface HistoryItem {
  id: string;
  dataset_name: string;
  k_value: number;
  silhouette_score: number | null;
  created_at: string;
}

interface PreprocessResult {
  dataset_name: string;
  rows_before: number;
  rows_after: number;
  missing_values_handled: number;
  outliers_removed: number;
  pre_scale_distributions: Record<string, number[]>;
  post_scale_distributions: Record<string, number[]>;
  cleaned_csv_b64: string;
}

interface DatasetStats {
  preview: any[];
  statistics: any[];
  validation: {
    missing_values: number;
    duplicate_rows: number;
    columns_with_missing: string[];
    total_rows: number;
    total_columns: number;
  };
}

interface RFMRecord {
  customer_id: string | number;
  recency: number;
  frequency: number;
  monetary_value: number;
  avg_order_value: number;
  purchase_rate: number;
  customer_lifetime_value: number;
}

interface RFMResult {
  success: boolean;
  data: RFMRecord[];
  preview: RFMRecord[];
  rfm_csv_b64: string;
  columns: string[];
  summary: {
    total_customers: number;
    avg_recency: number;
    avg_frequency: number;
    avg_monetary: number;
  };
}

const COLORS = ['#3b82f6', '#8b5cf6', '#d946ef', '#10b981', '#f59e0b', '#ef4444', '#06b6d4', '#8b5cf6', '#f43f5e'];

/* ---------- Toast System ---------- */
type ToastType = 'success' | 'error' | 'info' | 'warning';
interface Toast { id: number; type: ToastType; title: string; message?: string; }

const TOAST_ICONS: Record<ToastType, React.ReactNode> = {
  success: <CheckCircle size={18} />,
  error:   <XCircle size={18} />,
  info:    <Info size={18} />,
  warning: <WifiOff size={18} />,
};

const TOAST_COLORS: Record<ToastType, string> = {
  success: '#10b981',
  error:   '#ef4444',
  info:    '#3b82f6',
  warning: '#f59e0b',
};

function ToastContainer({ toasts, onDismiss }: { toasts: Toast[]; onDismiss: (id: number) => void }) {
  return (
    <div className="toast-container">
      {toasts.map(t => (
        <div key={t.id} className="toast" style={{ borderLeft: `4px solid ${TOAST_COLORS[t.type]}` }}>
          <span style={{ color: TOAST_COLORS[t.type], flexShrink: 0 }}>{TOAST_ICONS[t.type]}</span>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="toast-title">{t.title}</div>
            {t.message && <div className="toast-msg">{t.message}</div>}
          </div>
          <button className="toast-close" onClick={() => onDismiss(t.id)}>✕</button>
        </div>
      ))}
    </div>
  );
}

/* ---------- Slogans défilants ---------- */
const TAGLINES = ['Découvrez des modèles cachés.', 'Segmentez votre audience.', 'Engagez les bons clients.', 'Propulsé par K-Means & PCA.'];

function TypingTagline() {
  const [display, setDisplay] = useState('');
  const [tagIdx, setTagIdx] = useState(0);
  const [typing, setTyping] = useState(true);
  const [charIdx, setCharIdx] = useState(0);

  useEffect(() => {
    const current = TAGLINES[tagIdx];
    let timeout: ReturnType<typeof setTimeout>;

    if (typing) {
      if (charIdx < current.length) {
        timeout = setTimeout(() => {
          setDisplay(current.slice(0, charIdx + 1));
          setCharIdx(c => c + 1);
        }, 45);
      } else {
        timeout = setTimeout(() => setTyping(false), 1800);
      }
    } else {
      if (charIdx > 0) {
        timeout = setTimeout(() => {
          setDisplay(current.slice(0, charIdx - 1));
          setCharIdx(c => c - 1);
        }, 25);
      } else {
        setTagIdx(i => (i + 1) % TAGLINES.length);
        setTyping(true);
      }
    }
    return () => clearTimeout(timeout);
  }, [charIdx, tagIdx, typing]);

  return (
    <span className="typing-tagline">
      {display}
      <span className="typing-cursor">|</span>
    </span>
  );
}

/* ---------- Animated counter ---------- */
function AnimatedNumber({ target, suffix = '' }: { target: number; suffix?: string }) {
  const [value, setValue] = useState(0);
  useEffect(() => {
    let start = 0;
    const duration = 900;
    const step = 16;
    const increment = target / (duration / step);
    const timer = setInterval(() => {
      start += increment;
      if (start >= target) {
        setValue(target);
        clearInterval(timer);
      } else {
        setValue(Math.floor(start));
      }
    }, step);
    return () => clearInterval(timer);
  }, [target]);
  return <>{value.toLocaleString()}{suffix}</>;
}

/* ---------- Cluster label helper ---------- */
const CLUSTER_LABELS: Record<string, { emoji: string; label: string; color: string }> = {
  high_income_high_spend:  { emoji: '💎', label: 'Haute Valeur', color: '#3b82f6' },
  high_income_low_spend:   { emoji: '💼', label: 'Épargnants Conservateurs', color: '#8b5cf6' },
  low_income_high_spend:   { emoji: '🛍️', label: 'Acheteurs Impulsifs', color: '#d946ef' },
  low_income_low_spend:    { emoji: '📉', label: 'Soucieux du Budget', color: '#10b981' },
  mid:                     { emoji: '⚖️', label: 'Dépensiers Équilibrés', color: '#f59e0b' },
};

function getClusterInsight(avgIncome: number, avgSpending: number, idx: number) {
  if (avgIncome > 70 && avgSpending > 60) return CLUSTER_LABELS.high_income_high_spend;
  if (avgIncome > 70 && avgSpending <= 60) return CLUSTER_LABELS.high_income_low_spend;
  if (avgIncome <= 50 && avgSpending > 60) return CLUSTER_LABELS.low_income_high_spend;
  if (avgIncome <= 50 && avgSpending <= 40) return CLUSTER_LABELS.low_income_low_spend;
  return { emoji: '⚖️', label: 'Dépensiers Équilibrés', color: COLORS[idx % COLORS.length] };
}

/* ---------- CSV export helper ---------- */
function exportCSV(points: Point[]) {
  const header = 'id,cluster,age,income,spending_score,pc1,pc2\n';
  const rows = points.map(p =>
    `${p.id},${p.cluster},${p.age},${p.income},${p.spending_score},${p.pc1.toFixed(4)},${p.pc2.toFixed(4)}`
  ).join('\n');
  const blob = new Blob([header + rows], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'segmentation_results.csv';
  a.click();
  URL.revokeObjectURL(url);
}

/* ---------- How it Works cards ---------- */
const HOW_STEPS = [
  { icon: <UploadCloud size={28} />, title: 'Télécharger CSV', desc: 'Téléchargez un ensemble de données client ou utilisez les données Mall Customers intégrées.' },
  { icon: <Cpu size={28} />, title: 'Exécuter le Modèle', desc: 'Le clustering K-Means avec réduction de dimensionnalité PCA segmente vos données instantanément.' },
  { icon: <Search size={28} />, title: 'Explorer les Segments', desc: 'Plongez dans des graphiques interactifs, les moyennes des clusters et téléchargez vos résultats.' },
];

/* ---------- Main App ---------- */
export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [kValue, setKValue] = useState<number>(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ClusteringResult | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [toasts, setToasts] = useState<Toast[]>([]);
  
  // New Preprocessing State
  const [prepLoading, setPrepLoading] = useState(false);
  const [prepResult, setPrepResult] = useState<PreprocessResult | null>(null);
  const [prepConfig, setPrepConfig] = useState({
    imputation: 'mean',
    scaling: 'standard',
    outlierThreshold: 1.5
  });

  const [datasetStats, setDatasetStats] = useState<DatasetStats | null>(null);
  const [statsLoading, setStatsLoading] = useState(false);
  const [activeTab, setActiveTab] = useState<'preview' | 'stats' | 'validation'>('preview');

  // New RFM State
  const [rfmResult, setRfmResult] = useState<RFMResult | null>(null);
  const [isRfmLoading, setIsRfmLoading] = useState(false);
  const [rfmPage, setRfmPage] = useState(1);
  const [rfmSort, setRfmSort] = useState<{ key: keyof RFMRecord; dir: 'asc' | 'desc' }>({ key: 'monetary_value', dir: 'desc' });

  const toastIdRef = useRef(0);

  const showToast = useCallback((type: ToastType, title: string, message?: string, duration = 4000) => {
    const id = ++toastIdRef.current;
    setToasts(prev => [...prev, { id, type, title, message }]);
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), duration);
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts(prev => prev.filter(t => t.id !== id));
  }, []);

  useEffect(() => {
    fetchHistory();
    fetchDatasetStats(); // Fetch for default dataset
  }, []);

  const fetchDatasetStats = async (customFile?: File) => {
    setStatsLoading(true);
    const formData = new FormData();
    if (customFile) formData.append('file', customFile);
    
    try {
      const res = await axios.post(`${API_BASE_URL}/dataset-stats`, formData);
      if (res.data.success) {
        setDatasetStats(res.data);
      }
    } catch (err) {
      console.error("Failed to fetch stats", err);
    } finally {
      setStatsLoading(false);
    }
  };

  const fetchHistory = async (silent = true) => {
    try {
      const res = await axios.get(`${API_BASE_URL}/history`, { timeout: 5000 });
      if (res.data.success) setHistory(res.data.history);
    } catch (err) {
      // Silently ignore — backend may not be running yet
      if (!silent) console.warn('History fetch failed:', err);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const chosen = e.target.files[0];
      setFile(chosen);
      setPrepResult(null); 
      setResult(null);     
      setRfmResult(null);
      fetchDatasetStats(chosen); // Fetch stats for the new file
      showToast('success', 'Fichier téléchargé avec succès !', `"${chosen.name}" est prêt à être traité.`);
    }
  };

  const handleCalculateRFM = async () => {
    setIsRfmLoading(true);
    setRfmResult(null);
    setError(null);

    const formData = new FormData();
    if (file) formData.append('file', file);
    
    try {
      const res = await axios.post(`${API_BASE_URL}/rfm-engine`, formData);
      if (res.data.success) {
        setRfmResult(res.data);
        showToast('success', 'Matrice RFM Générée', 'Les caractéristiques R, F et M ont été calculées.');
      }
    } catch (err: any) {
      console.error("RFM Engine failed", err);
      showToast('error', 'Erreur RFM', err.response?.data?.detail || 'Le calcul RFM a échoué');
    } finally {
      setIsRfmLoading(false);
    }
  };

  const handlePreprocess = async () => {
    setPrepLoading(true);
    setPrepResult(null);
    setResult(null);
    setError(null);

    const formData = new FormData();
    if (file) formData.append('file', file);
    formData.append('imputation_method', prepConfig.imputation);
    formData.append('scaling_method', prepConfig.scaling);
    formData.append('outlier_threshold', prepConfig.outlierThreshold.toString());

    try {
      const res = await axios.post(`${API_BASE_URL}/preprocess`, formData);
      if (res.data.success) {
        setPrepResult(res.data);
        showToast('success', 'Prétraitement terminé', 'Vos données sont nettoyées et mises à l\'échelle.');
      }
    } catch (err: any) {
      const isNetwork = !err.response || err.code === 'ERR_NETWORK';
      setError(isNetwork ? 'Serveur hors ligne' : (err.response?.data?.detail || 'Le prétraitement a échoué'));
      showToast('error', 'Erreur de Prétraitement', isNetwork ? 'Le serveur est hors ligne' : err.message);
    } finally {
      setPrepLoading(false);
    }
  };

  const handleRunClustering = async () => {
    setLoading(true);
    setError(null);
    setResult(null);
    
    const formData = new FormData();
    
    // Priority: RFM Result -> Preprocessed Result -> Raw File
    if (rfmResult) {
      formData.append('cleaned_csv_b64', rfmResult.rfm_csv_b64);
    } else if (prepResult) {
      formData.append('cleaned_csv_b64', prepResult.cleaned_csv_b64);
    } else if (file) {
      formData.append('file', file);
    }
    
    formData.append('k', kValue.toString());
    
    try {
      const res = await axios.post(`${API_BASE_URL}/cluster`, formData);
      if (res.data.success) {
        setResult(res.data);
        fetchHistory();
        showToast('success', 'Clustering terminé !', `${kValue} segments de clients identifiés.`);
      }
    } catch (err: any) {
      const isNetwork = !err.response || err.code === 'ERR_NETWORK';
      setError(isNetwork ? 'Serveur hors ligne' : (err.response?.data?.detail || 'Le clustering a échoué'));
      showToast('error', 'Erreur de Clustering', isNetwork ? 'Le serveur est hors ligne' : err.message);
    } finally {
      setLoading(false);
    }
  };

  const CustomTooltip = ({ active, payload }: any) => {
    if (active && payload && payload.length) {
      const data = payload[0].payload;
      if (data.isCentroid) return null;
      return (
        <div className="custom-tooltip">
          <p style={{ fontWeight: 600, color: 'white', marginBottom: '8px' }}>Client {data.id}</p>
          <p style={{ color: '#94a3b8', fontSize: '13px' }}>Cluster : <span style={{ color: COLORS[data.cluster % COLORS.length] }}>{data.cluster}</span></p>
          <p style={{ color: '#94a3b8', fontSize: '13px' }}>Âge : <span style={{ color: 'white' }}>{data.age}</span></p>
          <p style={{ color: '#94a3b8', fontSize: '13px' }}>Revenu : <span style={{ color: 'white' }}>{data.income}k $</span></p>
          <p style={{ color: '#94a3b8', fontSize: '13px' }}>Score de Dépense : <span style={{ color: 'white' }}>{data.spending_score}</span></p>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="app-container">
      <Experience3D />
      <ToastContainer toasts={toasts} onDismiss={dismissToast} />

      {/* Sidebar */}
      <aside className="sidebar">
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '40px' }}>
          <div className="brand-icon">
            <Activity size={22} />
          </div>
          <div>
            <h2 style={{ fontSize: '1.15rem', fontWeight: 700, letterSpacing: '-0.02em' }}>ClusterAI</h2>
            <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '1px' }}>Studio de Segmentation</p>
          </div>
        </div>

        <h3 style={{ fontSize: '0.8rem', textTransform: 'uppercase', color: 'var(--text-muted)', letterSpacing: '0.08em', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Database size={14} /> Analyses Passées
        </h3>

        <div className="history-list" style={{ flex: 1, overflowY: 'auto' }}>
          {history.length === 0 ? (
            <div className="empty-history">
              <BarChart3 size={28} opacity={0.3} />
              <p>Pas encore d'historique.</p>
            </div>
          ) : (
            history.map((item) => (
              <div key={item.id} className="history-item">
                <div className="history-item-header">
                  <span className="history-item-title">K = {item.k_value}</span>
                  {item.silhouette_score && (
                    <span className="badge">{(item.silhouette_score * 100).toFixed(0)}%</span>
                  )}
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{item.dataset_name}</div>
                <div style={{ fontSize: '0.73rem', color: 'rgba(255,255,255,0.25)', marginTop: '6px' }}>
                  {new Date(item.created_at).toLocaleString()}
                </div>
              </div>
            ))
          )}
        </div>

        {/* Sidebar footer tip */}
        <div className="sidebar-tip" style={{ marginBottom: '24px' }}>
          <TrendingUp size={14} />
          <span>Score de silhouette &gt; 0,5 = excellent clustering</span>
        </div>

        {/* Preprocessing Settings */}
        <div className="sidebar-section">
          <h3 style={{ fontSize: '0.8rem', textTransform: 'uppercase', color: 'var(--text-muted)', letterSpacing: '0.08em', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Cpu size={14} /> Prétraitement
          </h3>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div className="input-group">
              <label className="input-label">Valeurs Manquantes</label>
              <select 
                className="input-field" 
                value={prepConfig.imputation}
                onChange={e => setPrepConfig(prev => ({ ...prev, imputation: e.target.value }))}
              >
                <option value="mean">Moyenne</option>
                <option value="median">Médiane</option>
                <option value="most_frequent">Plus Fréquent</option>
                <option value="drop">Supprimer Lignes</option>
                <option value="none">Aucun</option>
              </select>
            </div>

            <div className="input-group">
              <label className="input-label">Normalisation</label>
              <select 
                className="input-field" 
                value={prepConfig.scaling}
                onChange={e => setPrepConfig(prev => ({ ...prev, scaling: e.target.value }))}
              >
                <option value="standard">StandardScaler</option>
                <option value="minmax">MinMaxScaler</option>
                <option value="robust">RobustScaler</option>
                <option value="none">Aucun</option>
              </select>
            </div>

            <div className="input-group">
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <label className="input-label">Seuil d'Anomalies</label>
                <span style={{ fontSize: '0.75rem', color: 'var(--primary)', fontWeight: 600 }}>{prepConfig.outlierThreshold}x</span>
              </div>
              <input 
                type="range" 
                min="1.5" 
                max="3.0" 
                step="0.1" 
                className="prep-slider"
                value={prepConfig.outlierThreshold}
                onChange={e => setPrepConfig(prev => ({ ...prev, outlierThreshold: parseFloat(e.target.value) }))}
              />
            </div>

            <button 
              className="btn btn-secondary" 
              onClick={handlePreprocess} 
              disabled={prepLoading}
              style={{ padding: '10px' }}
            >
              {prepLoading ? <span className="loader" style={{ width: '18px', height: '18px' }} /> : 'Appliquer le Prétraitement'}
            </button>
          </div>
        </div>

        {/* RFM Matrix Trigger */}
        <div className="sidebar-section">
          <h3 style={{ fontSize: '0.8rem', textTransform: 'uppercase', color: 'var(--text-muted)', letterSpacing: '0.08em', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <TrendingUp size={14} /> Ingénierie de Caract.
          </h3>
          <button 
            className="btn btn-primary" 
            onClick={handleCalculateRFM} 
            disabled={isRfmLoading}
            style={{ width: '100%', padding: '10px' }}
          >
            {isRfmLoading ? <span className="loader" style={{ width: '18px', height: '18px' }} /> : 'Générer Matrice RFM'}
          </button>
          <p style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '8px', lineHeight: '1.4' }}>
            Transformez vos données transactionnelles en caractéristiques de comportement (Récence, Fréquence, Montant).
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content">

        {/* Hero Header */}
        <div className="hero-header animate-fade-in">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
            <div>
              <div className="hero-badge">
                <span className="hero-badge-dot" />
                Apprentissage Automatique · Non Supervisé
              </div>
              <h1 className="title-gradient">Segmentation Client</h1>
              <p className="subtitle"><TypingTagline /></p>
            </div>
            
            {/* Workflow Steps */}
            <div className="workflow-steps">
              <div className={`step-item ${file ? 'done' : 'active'}`}>
                <span className="step-num">{file ? '✓' : '1'}</span>
                <span className="step-label">Télécharger</span>
              </div>
              <div className="step-line" />
              <div className={`step-item ${prepResult ? 'done' : (file ? 'active' : 'pending')}`}>
                <span className="step-num">{prepResult ? '✓' : '2'}</span>
                <span className="step-label">Nettoyer</span>
              </div>
              <div className="step-line" />
              <div className={`step-item ${result ? 'active' : 'pending'}`}>
                <span className="step-num">3</span>
                <span className="step-label">Résultats</span>
              </div>
            </div>
          </div>
        </div>

        {/* How it Works — shown before results */}
        {!result && (
          <div className="how-it-works animate-fade-in animate-delay-1">
            {HOW_STEPS.map((step, i) => (
              <div key={i} className="how-step glass-panel">
                <div className="how-step-icon">{step.icon}</div>
                <div>
                  <div className="how-step-num">Étape {i + 1}</div>
                  <div className="how-step-title">{step.title}</div>
                  <div className="how-step-desc">{step.desc}</div>
                </div>
              </div>
            ))}
          </div>
        )}

        <div className="dashboard-grid">
          {/* Left Column */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>

            {/* Config Card */}
            <div className="glass-panel animate-fade-in animate-delay-1" style={{ padding: '32px' }}>
              <h2 style={{ fontSize: '1.15rem', fontWeight: 600, marginBottom: '24px', display: 'flex', alignItems: 'center', gap: '10px' }}>
                <UploadCloud size={20} color="var(--primary)" /> Configuration des Données
              </h2>

              <div className="config-row">
                <label className="upload-zone">
                  <UploadCloud className="upload-icon" />
                  <div>
                    <span style={{ color: 'white', fontWeight: 500 }}>{file ? file.name : 'Cliquez pour charger le CSV'}</span>
                    <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginTop: '4px' }}>
                      Laissez vide pour utiliser l'ensemble de données Mall Customers par défaut
                    </p>
                  </div>
                  <input type="file" accept=".csv" onChange={handleFileChange} style={{ display: 'none' }} />
                </label>

                <div className="k-control">
                  <label className="input-label" htmlFor="k-value">Clusters (K)</label>
                  <input
                    id="k-value"
                    type="number"
                    min={2}
                    max={15}
                    className="input-field k-input"
                    value={kValue}
                    onChange={e => setKValue(parseInt(e.target.value) || 5)}
                  />
                  <button className="btn" onClick={handleRunClustering} disabled={loading} style={{ marginTop: 'auto' }}>
                    {loading ? <span className="loader" /> : <><BarChart3 size={18} /> Exécuter le Modèle</>}
                  </button>
                </div>
              </div>

              {error && (
                <div className="error-banner">
                  <AlertCircle size={18} /> {error}
                </div>
              )}
            </div>

            {/* Dataset Overview Panel */}
            <div className="glass-panel animate-fade-in animate-delay-1" style={{ padding: '0' }}>
              <div style={{ padding: '24px 32px', borderBottom: '1px solid var(--border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <h2 style={{ fontSize: '1.15rem', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '10px' }}>
                  <TrendingUp size={18} color="var(--primary)" /> Aperçu du Jeu de Données
                </h2>
                
                <div className="overview-tabs">
                  <button className={`tab-btn ${activeTab === 'preview' ? 'active' : ''}`} onClick={() => setActiveTab('preview')}>Aperçu des Données</button>
                  <button className={`tab-btn ${activeTab === 'stats' ? 'active' : ''}`} onClick={() => setActiveTab('stats')}>Statistiques</button>
                  <button className={`tab-btn ${activeTab === 'validation' ? 'active' : ''}`} onClick={() => setActiveTab('validation')}>Validation</button>
                </div>
              </div>

              <div style={{ padding: '32px' }}>
                {statsLoading ? (
                  <div style={{ height: '300px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                    <span className="loader" style={{ width: '40px', height: '40px' }} />
                  </div>
                ) : datasetStats ? (
                  <>
                    {activeTab === 'preview' && (
                      <div className="data-table-wrapper animate-fade-in">
                        <table className="data-table">
                          <thead>
                            <tr>
                              {datasetStats.preview.length > 0 && Object.keys(datasetStats.preview[0]).map(key => (
                                <th key={key}>{key}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {datasetStats.preview.map((row, idx) => (
                              <tr key={idx}>
                                {Object.values(row).map((val: any, vIdx) => (
                                  <td key={vIdx}>{val !== null ? val : <span style={{ color: 'var(--accent)', fontWeight: 'bold' }}>NaN</span>}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                        <div style={{ marginTop: '16px', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                          Affichage des 10 premières lignes sur {datasetStats.validation.total_rows} enregistrements au total.
                        </div>
                      </div>
                    )}

                    {activeTab === 'stats' && (
                      <div className="data-table-wrapper animate-fade-in">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Caractéristique</th>
                              <th>Min</th>
                              <th>Max</th>
                              <th>Moyenne</th>
                              <th>Médiane</th>
                              <th>Écart Type</th>
                            </tr>
                          </thead>
                          <tbody>
                            {datasetStats.statistics.map((stat, idx) => (
                              <tr key={idx}>
                                <td style={{ fontWeight: 600 }}>{stat.column}</td>
                                <td>{typeof stat.min === 'number' ? stat.min.toFixed(2) : '-'}</td>
                                <td>{typeof stat.max === 'number' ? stat.max.toFixed(2) : '-'}</td>
                                <td>{typeof stat.mean === 'number' ? stat.mean.toFixed(2) : '-'}</td>
                                <td>{typeof stat.median === 'number' ? stat.median.toFixed(2) : '-'}</td>
                                <td>{typeof stat.std === 'number' ? stat.std.toFixed(2) : '-'}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {activeTab === 'validation' && (
                      <div className="validation-grid animate-fade-in">
                        <div className="v-card">
                          <div className="v-label">Valeurs Manquantes</div>
                          <div className={`v-value ${datasetStats.validation.missing_values > 0 ? 'warning' : 'success'}`}>
                            {datasetStats.validation.missing_values}
                          </div>
                          {datasetStats.validation.columns_with_missing.length > 0 && (
                            <div className="v-detail">Affected: {datasetStats.validation.columns_with_missing.join(', ')}</div>
                          )}
                        </div>
                        <div className="v-card">
                          <div className="v-label">Lignes en Double</div>
                          <div className={`v-value ${datasetStats.validation.duplicate_rows > 0 ? 'warning' : 'success'}`}>
                            {datasetStats.validation.duplicate_rows}
                          </div>
                        </div>
                        <div className="v-card">
                          <div className="v-label">Total Colonnes</div>
                          <div className="v-value">{datasetStats.validation.total_columns}</div>
                        </div>
                        <div className="v-card">
                          <div className="v-label">Points de Données</div>
                          <div className="v-value">{(datasetStats.validation.total_rows * datasetStats.validation.total_columns).toLocaleString()}</div>
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <div style={{ textAlign: 'center', color: 'var(--text-muted)' }}>No statistics available.</div>
                )}
              </div>
            </div>

            {/* RFM Matrix Preview Panel */}
            {rfmResult && (
              <div className="glass-panel animate-fade-in" style={{ padding: '0' }}>
                <div style={{ padding: '24px 32px', borderBottom: '1px solid var(--border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <h2 style={{ fontSize: '1.15rem', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <Database size={18} color="var(--primary)" /> Aperçu de la Matrice RFM
                  </h2>
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    Total : {rfmResult.summary.total_customers} clients
                  </div>
                </div>

                <div style={{ padding: '32px' }}>
                  <div className="data-table-wrapper">
                    <table className="data-table">
                      <thead>
                        <tr>
                          {['customer_id', 'recency', 'frequency', 'monetary_value', 'avg_order_value', 'customer_lifetime_value', 'purchase_rate'].map(key => (
                            <th 
                              key={key} 
                              onClick={() => {
                                const dir = rfmSort.key === key && rfmSort.dir === 'desc' ? 'asc' : 'desc';
                                setRfmSort({ key: key as keyof RFMRecord, dir });
                              }}
                              style={{ cursor: 'pointer', userSelect: 'none' }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                                {key === 'customer_id' ? 'ID Client' : 
                                 key === 'recency' ? 'Récence' : 
                                 key === 'frequency' ? 'Fréquence' : 
                                 key === 'monetary_value' ? 'Montant' : 
                                 key === 'avg_order_value' ? 'Panier Moyen' : 
                                 key === 'customer_lifetime_value' ? 'Valeur Vie (CLV)' : 'Taux d\'Achat'}
                                {rfmSort.key === key && (
                                  <span style={{ fontSize: '0.7rem', color: 'var(--primary)' }}>
                                    {rfmSort.dir === 'desc' ? '▼' : '▲'}
                                  </span>
                                )}
                              </div>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {[...rfmResult.data]
                          .sort((a, b) => {
                            const valA = a[rfmSort.key];
                            const valB = b[rfmSort.key];
                            return rfmSort.dir === 'desc' ? (valB as any) - (valA as any) : (valA as any) - (valB as any);
                          })
                          .slice((rfmPage - 1) * 10, rfmPage * 10)
                          .map((row, idx) => (
                            <tr key={idx}>
                              <td style={{ fontWeight: 600 }}>{row.customer_id}</td>
                              <td>{row.recency} j</td>
                              <td>{row.frequency}</td>
                              <td style={{ color: 'var(--primary)', fontWeight: 600 }}>{row.monetary_value.toFixed(2)} $</td>
                              <td>{row.avg_order_value.toFixed(2)} $</td>
                              <td style={{ color: 'var(--accent-pink)', fontWeight: 600 }}>{row.customer_lifetime_value.toFixed(2)} $</td>
                              <td>{row.purchase_rate.toFixed(2)} /mois</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>

                  <div style={{ marginTop: '24px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                      Page {rfmPage} sur {Math.ceil(rfmResult.data.length / 10)}
                    </div>
                    <div style={{ display: 'flex', gap: '8px' }}>
                      <button 
                        className="btn btn-secondary" 
                        style={{ padding: '6px 12px', fontSize: '0.8rem' }}
                        disabled={rfmPage === 1}
                        onClick={() => setRfmPage(p => p - 1)}
                      >
                        Précédent
                      </button>
                      <button 
                        className="btn btn-secondary" 
                        style={{ padding: '6px 12px', fontSize: '0.8rem' }}
                        disabled={rfmPage >= Math.ceil(rfmResult.data.length / 10)}
                        onClick={() => setRfmPage(p => p + 1)}
                      >
                        Suivant
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* Preprocessing Summary */}
            {prepResult && (
              <div className="glass-panel animate-fade-in" style={{ padding: '24px' }}>
                <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '20px', display: 'flex', alignItems: 'center', gap: '10px' }}>
                  <TrendingUp size={18} color="var(--primary)" /> Résumé du Prétraitement
                </h2>
                
                <div className="prep-summary-grid">
                  <div className="prep-stat">
                    <span className="prep-stat-label">Lignes Initiales</span>
                    <span className="prep-stat-value">{prepResult.rows_before}</span>
                  </div>
                  <div className="prep-stat">
                    <span className="prep-stat-label">Manquantes Traitées</span>
                    <span className="prep-stat-value">{prepResult.missing_values_handled}</span>
                  </div>
                  <div className="prep-stat">
                    <span className="prep-stat-label">Anomalies Supprimées</span>
                    <span className="prep-stat-value">{prepResult.outliers_removed}</span>
                  </div>
                  <div className="prep-stat highlight">
                    <span className="prep-stat-label">Jeu de Données Final</span>
                    <span className="prep-stat-value">{prepResult.rows_after}</span>
                  </div>
                </div>

                <div className="distribution-hint">
                  Les données ont été nettoyées et {prepConfig.scaling !== 'none' ? `mises à l'échelle via ${prepConfig.scaling}` : 'conservées à l\'échelle d\'origine'}.
                </div>
              </div>
            )}

            {/* Chart */}
            {result && (
              <div className="glass-panel animate-fade-in animate-delay-2" style={{ padding: '32px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px', flexWrap: 'wrap', gap: '12px' }}>
                  <h2 style={{ fontSize: '1.15rem', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <Activity size={20} color="var(--accent-purple)" /> Graphique de Dispersion PCA
                  </h2>
                  <button className="btn-export" onClick={() => exportCSV(result.points)}>
                    <Download size={15} /> Exporter CSV
                  </button>
                </div>

                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis
                        type="number" dataKey="pc1" name="PC1"
                        tick={{ fill: '#94a3b8' }}
                        axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
                        tickLine={false}
                        label={{ value: `PC1 (${(result.explained_variance[0] * 100).toFixed(1)}%)`, position: 'insideBottomRight', offset: -10, fill: '#94a3b8' }}
                      />
                      <YAxis
                        type="number" dataKey="pc2" name="PC2"
                        tick={{ fill: '#94a3b8' }}
                        axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
                        tickLine={false}
                        label={{ value: `PC2 (${(result.explained_variance[1] * 100).toFixed(1)}%)`, angle: -90, position: 'insideLeft', fill: '#94a3b8' }}
                      />
                      <RechartsTooltip cursor={{ strokeDasharray: '3 3', stroke: 'rgba(255,255,255,0.2)' }} content={<CustomTooltip />} />
                      <Scatter name="Customers" data={result.points} fill="#8884d8">
                        {result.points.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={COLORS[entry.cluster % COLORS.length]} />
                        ))}
                      </Scatter>
                      <Scatter name="Centroids" data={result.centroids.map(c => ({ ...c, isCentroid: true }))} fill="#ffffff" shape="cross" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>

          {/* Right Column */}
          {result && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>

              {/* Stats */}
              <div className="glass-panel animate-fade-in animate-delay-3" style={{ padding: '28px' }}>
                <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '20px' }}>Résumé Analytique</h2>
                <div className="stats-grid">
                  <div className="stat-card" style={{ background: 'rgba(59,130,246,0.1)', border: '1px solid rgba(59,130,246,0.2)', borderRadius: '12px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <Users size={15} color="var(--primary)" />
                      <span className="stat-title">Total Points</span>
                    </div>
                    <span className="stat-value"><AnimatedNumber target={result.points.length} /></span>
                  </div>
                  <div className="stat-card" style={{ background: 'rgba(139,92,246,0.1)', border: '1px solid rgba(139,92,246,0.2)', borderRadius: '12px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <BarChart3 size={15} color="var(--accent-purple)" />
                      <span className="stat-title">Clusters (K)</span>
                    </div>
                    <span className="stat-value"><AnimatedNumber target={result.k} /></span>
                  </div>
                  {result.silhouette_score && (
                    <div className="stat-card" style={{ gridColumn: '1 / -1', background: 'rgba(217,70,239,0.1)', border: '1px solid rgba(217,70,239,0.2)', borderRadius: '12px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <Activity size={15} color="var(--accent-pink)" />
                        <span className="stat-title">Score de Silhouette</span>
                      </div>
                      <span className="stat-value">
                        <AnimatedNumber target={parseFloat((result.silhouette_score * 100).toFixed(1))} />%
                      </span>
                    </div>
                  )}
                </div>
              </div>

              {/* Cluster Insight Cards */}
              <div className="glass-panel animate-fade-in animate-delay-3" style={{ padding: '28px' }}>
                <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '20px' }}>Aperçu des Clusters</h2>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  {Array.from({ length: result.k }).map((_, i) => {
                    const pts = result.points.filter(p => p.cluster === i);
                    if (pts.length === 0) return null;
                    const avgIncome = pts.reduce((s, p) => s + p.income, 0) / pts.length;
                    const avgSpending = pts.reduce((s, p) => s + p.spending_score, 0) / pts.length;
                    const insight = getClusterInsight(avgIncome, avgSpending, i);
                    const incPct = Math.min((avgIncome / 140) * 100, 100);
                    const spendPct = Math.min((avgSpending / 100) * 100, 100);

                    return (
                      <div key={i} className="insight-card" style={{ borderLeft: `3px solid ${insight.color}` }}>
                        <div className="insight-card-header">
                          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                            <span style={{ fontSize: '1.3rem' }}>{insight.emoji}</span>
                            <div>
                              <div style={{ fontWeight: 600, fontSize: '0.9rem' }}>Cluster {i}</div>
                              <div style={{ fontSize: '0.75rem', color: insight.color }}>{insight.label}</div>
                            </div>
                          </div>
                          <span className="badge" style={{ background: `${insight.color}22`, color: insight.color, borderColor: `${insight.color}44` }}>
                            {pts.length} pts
                          </span>
                        </div>
                        <div className="mini-bars">
                          <div className="mini-bar-row">
                            <span>Revenu</span>
                            <div className="mini-bar-track">
                              <div className="mini-bar-fill" style={{ width: `${incPct}%`, background: insight.color }} />
                            </div>
                            <span>{avgIncome.toFixed(0)}k $</span>
                          </div>
                          <div className="mini-bar-row">
                            <span>Dépense</span>
                            <div className="mini-bar-track">
                              <div className="mini-bar-fill" style={{ width: `${spendPct}%`, background: insight.color }} />
                            </div>
                            <span>{avgSpending.toFixed(0)}</span>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
