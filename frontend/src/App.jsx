import ReactMarkdown from "react-markdown";
﻿import { useEffect, useState } from "react";
import {
  Activity, ShieldAlert, ShieldCheck, Network, Layers3,
  RefreshCw, Search, Bell, ChevronRight, BrainCircuit,
  CircleDot, Server, Eye, AlertTriangle, FileSearch,
  Database, ArrowLeft, Clock3, Send, BookOpen
} from "lucide-react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, PieChart, Pie, Cell, Legend
} from "recharts";
import "./index.css";

const API = "http://127.0.0.1:8000";
const NAV = [
  { name: "Overview", icon: Layers3 },
  { name: "Anomaly Monitor", icon: ShieldAlert },
  { name: "Behaviour Clusters", icon: Network },
  { name: "QBEE Engine", icon: BrainCircuit },
  { name: "Investigations", icon: Eye }
];

const STATE_COLORS = {
  Candidate: "#4c9aff",
  Isolated: "#f0a44b",
  Trusted: "#37c995"
};

function App() {
  const [summary, setSummary] = useState(null);
  const [clusters, setClusters] = useState(null);
  const [profiles, setProfiles] = useState([]);
  const [anomalies, setAnomalies] = useState([]);
  const [anomalyTotal, setAnomalyTotal] = useState(0);
  const [anomalyPage, setAnomalyPage] = useState(1);
  const [onlyAnomalies, setOnlyAnomalies] = useState(true);
  const [investigation, setInvestigation] = useState(null);
  const [selectedBehavior, setSelectedBehavior] = useState("kmeans:0");
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);
  const [activeTab, setActiveTab] = useState("Overview");
  const [search, setSearch] = useState("");
  const [assistantQuestion, setAssistantQuestion] = useState("");
  const [assistantResult, setAssistantResult] = useState(null);
  const [assistantLoading, setAssistantLoading] = useState(false);

  async function getJSON(path) {
    const response = await fetch(`${API}${path}`);
    if (!response.ok) {
      const message = await response.text();
      throw new Error(`API error ${response.status}: ${message}`);
    }
    return response.json();
  }

  async function loadDashboard() {
    setLoading(true);
    setError("");
    try {
      const [s, c, p] = await Promise.all([
        getJSON("/summary"),
        getJSON("/clusters"),
        getJSON("/qbee/profiles")
      ]);
      setSummary(s);
      setClusters(c);
      setProfiles(p.profiles || []);
      setLastUpdated(new Date());
    } catch (err) {
      setError(err.message || "Unable to load dashboard data.");
    } finally {
      setLoading(false);
    }
  }

  async function loadAnomalies(page = 1, filter = onlyAnomalies) {
    try {
      const data = await getJSON(
        `/anomalies?page=${page}&page_size=20&only_anomalies=${filter}`
      );
      setAnomalies(data.records || []);
      setAnomalyTotal(data.total || 0);
      setAnomalyPage(page);
    } catch (err) {
      setError(err.message);
    }
  }

  async function loadInvestigation(behaviorId) {
    setSelectedBehavior(behaviorId);
    setDetailLoading(true);
    setInvestigation(null);
    setError("");
    try {
      const data = await getJSON(
        `/investigations/${encodeURIComponent(behaviorId)}`
      );
      setInvestigation(data);
    } catch (err) {
      setError(
        `Could not load the saved investigation for ${behaviorId}. ${err.message}`
      );
    } finally {
      setDetailLoading(false);
    }
  }

  async function askAssistant() {
    if (!assistantQuestion.trim() || assistantLoading) return;

    setAssistantLoading(true);
    setAssistantResult(null);

    try {
      const response = await fetch(`${API}/assistant/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          behavior_id: selectedBehavior,
          question: assistantQuestion.trim(),
          top_k: 5
        })
      });

      if (!response.ok) {
        const message = await response.text();
        throw new Error(`Assistant API error ${response.status}: ${message}`);
      }

      const data = await response.json();
      setAssistantResult(data);
    } catch (err) {
      setAssistantResult({ error: err.message || "Assistant request failed." });
    } finally {
      setAssistantLoading(false);
    }
  }

  useEffect(() => {
    loadDashboard();
  }, []);

  useEffect(() => {
    if (activeTab === "Anomaly Monitor") {
      loadAnomalies(1, onlyAnomalies);
    }
  }, [activeTab, onlyAnomalies]);

  useEffect(() => {
    if (activeTab === "Investigations" && !investigation) {
      loadInvestigation(selectedBehavior);
    }
  }, [activeTab]);

  const kmeansData = clusters
    ? Object.entries(clusters.kmeans_distribution).map(([name, value]) => ({
        name: `Cluster ${name}`,
        connections: value
      }))
    : [];

  const dbscanData = clusters
    ? Object.entries(clusters.dbscan_distribution).map(([name, value]) => ({
        name: name === "-1" ? "Noise" : `Cluster ${name}`,
        connections: value
      }))
    : [];

  const stateData = summary
    ? Object.entries(summary.qbee_states).map(([name, value]) => ({
        name: name.charAt(0).toUpperCase() + name.slice(1),
        value
      }))
    : [];

  const filteredProfiles = profiles.filter(profile =>
    profile.behavior_id.toLowerCase().includes(search.toLowerCase())
  );

  const formatPercent = value =>
    `${(Number(value || 0) * 100).toFixed(2)}%`;

  function navigate(tab) {
    setActiveTab(tab);
    setError("");
  }

  function openInvestigation(id) {
    setInvestigation(null);
    setAssistantResult(null);
    setAssistantQuestion("");
    setSelectedBehavior(id);
    setActiveTab("Investigations");
    loadInvestigation(id);
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><ShieldCheck size={23} /></div>
          <div>
            <h2>EMERGING<span>CYBER</span></h2>
            <p>INTELLIGENCE PLATFORM</p>
          </div>
        </div>

        <div className="side-label">WORKSPACE</div>
        <nav>
          {NAV.map(item => (
            <button
              key={item.name}
              className={`nav-item ${activeTab === item.name ? "active" : ""}`}
              onClick={() => navigate(item.name)}
            >
              <item.icon size={18} />
              <span>{item.name}</span>
              {activeTab === item.name && <ChevronRight size={15} />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot" />
            <div>
              <strong>System monitoring</strong>
              <small>Dashboard interface active</small>
            </div>
          </div>
          <p className="sidebar-version">EMERGING CYBER · v1.0.0</p>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <ChevronRight size={14} />
            <strong>{activeTab}</strong>
          </div>
          <div className="top-actions">
            <span className="environment"><span /> RESEARCH ENVIRONMENT</span>
            <button className="icon-button" title="Notifications">
              <Bell size={18} />
            </button>
            <button className="refresh-button" onClick={loadDashboard} disabled={loading}>
              <RefreshCw size={15} className={loading ? "spin" : ""} />
              Refresh
            </button>
          </div>
        </header>

        <section className="page-heading">
          <div>
            <div className="eyebrow">CYBERSECURITY / NETWORK INTELLIGENCE</div>
            <h1>{activeTab === "Overview" ? "Security Overview" : activeTab}</h1>
            <p>{pageDescription(activeTab)}</p>
          </div>
          <div className="updated">
            <span className="live-dot" />
            {lastUpdated ? `Updated ${lastUpdated.toLocaleTimeString()}` : "Waiting for data"}
          </div>
        </section>

        {error && (
          <div className="error-banner">
            <AlertTriangle size={18} />
            <span>{error}</span>
            <button onClick={() => {
              setError("");
              if (activeTab === "Investigations") loadInvestigation(selectedBehavior);
              else if (activeTab === "Anomaly Monitor") loadAnomalies(anomalyPage);
              else loadDashboard();
            }}>Retry</button>
          </div>
        )}

        {loading && !summary ? (
          <div className="loading-panel"><div className="loader" /><p>Loading network intelligence...</p></div>
        ) : summary ? (
          <>
            {activeTab === "Overview" && (
              <Overview
                summary={summary}
                clusters={clusters}
                profiles={profiles}
                anomalies={anomalies}
                kmeansData={kmeansData}
                stateData={stateData}
                formatPercent={formatPercent}
                openInvestigation={openInvestigation}
                navigate={navigate}
                loadAnomalies={loadAnomalies}
              />
            )}

            {activeTab === "Anomaly Monitor" && (
              <AnomalyView
                anomalies={anomalies}
                total={anomalyTotal}
                page={anomalyPage}
                onlyAnomalies={onlyAnomalies}
                setOnlyAnomalies={setOnlyAnomalies}
                loadAnomalies={loadAnomalies}
              />
            )}

            {activeTab === "Behaviour Clusters" && (
              <ClusterView
                clusters={clusters}
                kmeansData={kmeansData}
                dbscanData={dbscanData}
              />
            )}

            {activeTab === "QBEE Engine" && (
              <QbeeView
                profiles={profiles}
                search={search}
                setSearch={setSearch}
                formatPercent={formatPercent}
                openInvestigation={openInvestigation}
              />
            )}

            {activeTab === "Investigations" && (
              <InvestigationView
                profiles={profiles}
                selectedBehavior={selectedBehavior}
                setSelectedBehavior={openInvestigation}
                investigation={investigation}
                detailLoading={detailLoading}
                openInvestigation={openInvestigation}
                assistantQuestion={assistantQuestion}
                setAssistantQuestion={setAssistantQuestion}
                assistantResult={assistantResult}
                assistantLoading={assistantLoading}
                askAssistant={askAssistant}
              />
            )}
          </>
        ) : (
          <div className="loading-panel"><p>Dashboard data is unavailable.</p></div>
        )}

        <footer>
          <span>EMERGING CYBER <span className="footer-separator">/</span> NETWORK INTELLIGENCE</span>
          <span>UNSUPERVISED ANALYSIS · HUMAN-GOVERNED QBEE</span>
        </footer>
      </main>
    </div>
  );
}

function pageDescription(tab) {
  const descriptions = {
    "Overview": "Unsupervised network behaviour analysis and investigation.",
    "Anomaly Monitor": "Inspect Isolation Forest anomaly flags and their scores.",
    "Behaviour Clusters": "Explore K-Means and DBSCAN behavioural group distributions.",
    "QBEE Engine": "Monitor versioned behaviour profiles and governance states.",
    "Investigations": "Review saved evidence and knowledge-assisted profile investigations."
  };
  return descriptions[tab];
}

function Metric({ icon: Icon, label, value, detail, tone }) {
  return (
    <div className="metric-card">
      <div className={`metric-icon ${tone}`}><Icon size={20} /></div>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-detail">{detail}</div>
    </div>
  );
}

function Overview({ summary, clusters, profiles, anomalies, kmeansData, stateData, formatPercent, openInvestigation, navigate, loadAnomalies }) {
  return (
    <>
      <section className="metrics-grid">
        <Metric icon={Activity} label="Total Connections" value={summary.total_connections.toLocaleString()} detail="Network observations" tone="blue" />
        <Metric icon={ShieldAlert} label="Anomaly Flags" value={summary.anomalous_connections.toLocaleString()} detail={`${summary.anomaly_percentage}% of connections`} tone="orange" />
        <Metric icon={Network} label="Behaviour Clusters" value={summary.kmeans_clusters} detail={`${summary.dbscan_clusters} DBSCAN clusters`} tone="purple" />
        <Metric icon={BrainCircuit} label="QBEE Profiles" value={summary.qbee_profiles} detail={`${summary.qbee_observations.toLocaleString()} observations`} tone="green" />
      </section>

      <section className="content-grid">
        <div className="panel">
          <div className="panel-heading">
            <div><div className="panel-kicker">UNSUPERVISED LEARNING</div><h3>K-Means Distribution</h3><p>Connection distribution across behavioural groups</p></div>
            <span className="panel-tag">5 CLUSTERS</span>
          </div>
          <div className="chart-area">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={kmeansData} margin={{ top: 12, right: 10, left: -15, bottom: 2 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#263448" vertical={false} />
                <XAxis dataKey="name" stroke="#8290a5" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis stroke="#8290a5" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: "#121e30", border: "1px solid #34445c", borderRadius: 9, color: "#fff" }} />
                <Bar dataKey="connections" fill="#4c9aff" radius={[5, 5, 0, 0]} barSize={36} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <div className="panel-heading"><div><div className="panel-kicker">BEHAVIOUR GOVERNANCE</div><h3>QBEE State Registry</h3><p>Current profile state distribution</p></div></div>
          <div className="state-chart">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={stateData} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius={57} outerRadius={83} paddingAngle={5} stroke="none">
                  {stateData.map((entry, i) => <Cell key={i} fill={STATE_COLORS[entry.name] || "#8290a5"} />)}
                </Pie>
                <Tooltip contentStyle={{ background: "#121e30", border: "1px solid #34445c", borderRadius: 9 }} />
              </PieChart>
            </ResponsiveContainer>
            <div className="state-center"><strong>{summary.qbee_profiles}</strong><span>PROFILES</span></div>
          </div>
          <div className="legend">
            {stateData.map(item => <div key={item.name}><span style={{ background: STATE_COLORS[item.name] }} />{item.name}<strong>{item.value}</strong></div>)}
          </div>
        </div>
      </section>

      <section className="panel profiles-panel">
        <div className="panel-heading">
          <div><div className="panel-kicker">QBEE ENGINE</div><h3>Behaviour Profile Registry</h3><p>Current profile states and anomaly statistics</p></div>
          <button className="text-action" onClick={() => navigate("QBEE Engine")}>View all profiles <ChevronRight size={14} /></button>
        </div>
        <ProfileTable profiles={profiles.slice(0, 5)} formatPercent={formatPercent} openInvestigation={openInvestigation} />
      </section>

      <section className="bottom-grid">
        <div className="panel">
          <div className="panel-heading">
            <div><div className="panel-kicker">ISOLATION FOREST</div><h3>Recent Anomaly Flags</h3><p>Highest anomaly scores in the dataset</p></div>
            <button className="text-action" onClick={() => { loadAnomalies(1, true); navigate("Anomaly Monitor"); }}>View all <ChevronRight size={14} /></button>
          </div>
          <AnomalyRows anomalies={anomalies.slice(0, 5)} />
        </div>
        <div className="panel">
          <div className="panel-heading"><div><div className="panel-kicker">DATASET HEALTH</div><h3>Analysis Snapshot</h3><p>Current research dataset summary</p></div><Server size={19} className="muted-icon" /></div>
          <div className="snapshot-stat"><span>Normal connections</span><strong>{summary.normal_connections.toLocaleString()}</strong></div>
          <div className="progress-track"><div style={{ width: `${100 - summary.anomaly_percentage}%` }} /></div>
          <div className="snapshot-stat"><span>DBSCAN noise records</span><strong>{summary.dbscan_noise_records}</strong></div>
          <div className="snapshot-stat"><span>QBEE observations</span><strong>{summary.qbee_observations.toLocaleString()}</strong></div>
          <div className="snapshot-note"><ShieldCheck size={16} />Human approval is required before a profile can become trusted.</div>
        </div>
      </section>
    </>
  );
}

function ProfileTable({ profiles, formatPercent, openInvestigation }) {
  return (
    <div className="table-wrap">
      <table>
        <thead><tr><th>BEHAVIOUR ID</th><th>STATE</th><th>VERSION</th><th>OBSERVATIONS</th><th>ANOMALIES</th><th>ANOMALY RATE</th><th>REVIEW</th><th></th></tr></thead>
        <tbody>
          {profiles.map(p => (
            <tr key={p.behavior_id}>
              <td className="behavior-id"><CircleDot size={14} />{p.behavior_id}</td>
              <td><StateBadge status={p.status} /></td>
              <td>v{p.version}</td><td>{p.observations}</td><td>{p.anomalous_observations}</td>
              <td className="rate-value">{formatPercent(p.anomaly_rate)}</td>
              <td className={p.eligible_for_review ? "eligible" : "not-eligible"}>{p.eligible_for_review ? "Eligible" : "Not eligible"}</td>
              <td><button className="small-action" onClick={() => openInvestigation(p.behavior_id)}>Investigate</button></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function StateBadge({ status }) {
  return <span className={`state-badge ${status}`}>{status}</span>;
}

function AnomalyRows({ anomalies }) {
  return (
    <div className="anomaly-list">
      {anomalies.map((item, i) => (
        <div className="anomaly-row" key={`${item.timestamp}-${i}`}>
          <div className="anomaly-icon"><ShieldAlert size={16} /></div>
          <div className="anomaly-info"><strong>Flagged connection</strong><small>{item.timestamp ? new Date(item.timestamp).toLocaleString() : "Timestamp unavailable"}</small></div>
          <div className="score"><strong>{Number(item.anomaly_score).toFixed(4)}</strong><small>ANOMALY SCORE</small></div>
        </div>
      ))}
      {!anomalies.length && <p className="empty-cell">No anomaly records available.</p>}
    </div>
  );
}

function AnomalyView({ anomalies, total, page, onlyAnomalies, setOnlyAnomalies, loadAnomalies }) {
  const pages = Math.max(1, Math.ceil(total / 20));
  return (
    <>
      <div className="metrics-grid">
        <Metric icon={ShieldAlert} label="Matching Records" value={total.toLocaleString()} detail={onlyAnomalies ? "Flagged observations" : "All observations"} tone="orange" />
        <Metric icon={Activity} label="Current Page" value={`${page} / ${pages}`} detail="20 records per page" tone="blue" />
        <Metric icon={Database} label="Dataset Size" value="1,055" detail="Available observations" tone="purple" />
        <Metric icon={Eye} label="Detection Method" value="IF" detail="Isolation Forest" tone="green" />
      </div>
      <section className="panel profiles-panel">
        <div className="panel-heading">
          <div><div className="panel-kicker">ANOMALY EXPLORER</div><h3>Connection Anomaly Records</h3><p>Sorted by anomaly score, highest first</p></div>
          <label className="filter-control"><input type="checkbox" checked={onlyAnomalies} onChange={e => setOnlyAnomalies(e.target.checked)} /> Only flagged anomalies</label>
        </div>
        <AnomalyRows anomalies={anomalies} />
        <div className="pagination">
          <span>Showing {anomalies.length ? (page - 1) * 20 + 1 : 0}–{Math.min(page * 20, total)} of {total}</span>
          <div>
            <button disabled={page <= 1} onClick={() => loadAnomalies(page - 1)}>Previous</button>
            <button disabled={page >= pages} onClick={() => loadAnomalies(page + 1)}>Next</button>
          </div>
        </div>
      </section>
      <p className="disclaimer"><AlertTriangle size={14} />Anomaly flags indicate statistical deviation, not confirmed malicious activity.</p>
    </>
  );
}

function ClusterView({ clusters, kmeansData, dbscanData }) {
  return (
    <>
      <div className="metrics-grid">
        <Metric icon={Network} label="Total Records" value={clusters.total_records.toLocaleString()} detail="Clustered observations" tone="blue" />
        <Metric icon={Layers3} label="K-Means Groups" value={kmeansData.length} detail="Centroid-based clusters" tone="purple" />
        <Metric icon={CircleDot} label="DBSCAN Groups" value={dbscanData.length - 1} detail="Density-based clusters" tone="green" />
        <Metric icon={AlertTriangle} label="DBSCAN Noise" value={clusters.dbscan_noise_records} detail="Unassigned by DBSCAN" tone="orange" />
      </div>
      <section className="content-grid cluster-detail-grid">
        <div className="panel">
          <div className="panel-heading"><div><div className="panel-kicker">PARTITIONING METHOD</div><h3>K-Means Cluster Distribution</h3><p>Connections assigned to each K-Means group</p></div></div>
          <div className="large-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={kmeansData}><CartesianGrid strokeDasharray="3 3" stroke="#263448" vertical={false} /><XAxis dataKey="name" stroke="#8290a5" tick={{ fontSize: 10 }} /><YAxis stroke="#8290a5" tick={{ fontSize: 10 }} /><Tooltip contentStyle={{ background: "#121e30", border: "1px solid #34445c" }} /><Bar dataKey="connections" fill="#4c9aff" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
          <DistributionTable data={kmeansData} />
        </div>
        <div className="panel">
          <div className="panel-heading"><div><div className="panel-kicker">DENSITY-BASED METHOD</div><h3>DBSCAN Distribution</h3><p>Clusters and noise observations</p></div></div>
          <div className="large-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={dbscanData}><CartesianGrid strokeDasharray="3 3" stroke="#263448" vertical={false} /><XAxis dataKey="name" stroke="#8290a5" tick={{ fontSize: 9 }} interval={0} angle={-25} textAnchor="end" height={55} /><YAxis stroke="#8290a5" tick={{ fontSize: 10 }} /><Tooltip contentStyle={{ background: "#121e30", border: "1px solid #34445c" }} /><Bar dataKey="connections" fill="#9a83ed" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></div>
          <DistributionTable data={dbscanData} />
        </div>
      </section>
      <div className="snapshot-note"><AlertTriangle size={16} />DBSCAN noise represents observations not assigned to a density cluster under the configured parameters. It does not independently establish maliciousness.</div>
    </>
  );
}

function DistributionTable({ data }) {
  return <div className="distribution-list">{data.map(item => <div key={item.name}><span>{item.name}</span><strong>{item.connections.toLocaleString()}</strong></div>)}</div>;
}

function QbeeView({ profiles, search, setSearch, formatPercent, openInvestigation }) {
  const counts = profiles.reduce((acc, p) => {
    acc[p.status] = (acc[p.status] || 0) + 1;
    return acc;
  }, {});
  return (
    <>
      <div className="metrics-grid">
        <Metric icon={BrainCircuit} label="Total Profiles" value={profiles.length} detail="K-Means behaviour profiles" tone="blue" />
        <Metric icon={Eye} label="Candidate" value={counts.candidate || 0} detail="Under observation" tone="green" />
        <Metric icon={ShieldAlert} label="Isolated" value={counts.isolated || 0} detail="Requires investigation" tone="orange" />
        <Metric icon={ShieldCheck} label="Trusted" value={counts.trusted || 0} detail="Human-approved profiles" tone="purple" />
      </div>
      <section className="panel profiles-panel">
        <div className="panel-heading profile-heading">
          <div><div className="panel-kicker">QUARANTINED BEHAVIOUR EVOLUTION ENGINE</div><h3>Profile Governance Registry</h3><p>Versioned states, rolling anomaly rates and review eligibility</p></div>
          <div className="search-box"><Search size={16} /><input placeholder="Search profiles..." value={search} onChange={e => setSearch(e.target.value)} /></div>
        </div>
        <ProfileTable profiles={profiles.filter(p => p.behavior_id.toLowerCase().includes(search.toLowerCase()))} formatPercent={formatPercent} openInvestigation={openInvestigation} />
      </section>
      <section className="content-grid">
        {profiles.map(p => (
          <div className="panel profile-detail-card" key={p.behavior_id}>
            <div className="panel-heading"><div><div className="panel-kicker">BEHAVIOUR PROFILE</div><h3>{p.behavior_id}</h3></div><StateBadge status={p.status} /></div>
            <div className="snapshot-stat"><span>Lifetime anomaly rate</span><strong>{formatPercent(p.lifetime_anomaly_rate)}</strong></div>
            <div className="snapshot-stat"><span>Rolling anomaly rate</span><strong>{formatPercent(p.rolling_anomaly_rate)}</strong></div>
            <div className="snapshot-stat"><span>Rolling observations</span><strong>{p.rolling_observations}</strong></div>
            <div className="snapshot-stat"><span>Profile version</span><strong>v{p.version}</strong></div>
            <button className="refresh-button full-button" onClick={() => openInvestigation(p.behavior_id)}>Open investigation <ChevronRight size={14} /></button>
          </div>
        ))}
      </section>
      <div className="snapshot-note"><ShieldCheck size={16} />QBEE does not automatically promote profiles to trusted status. Human review is required.</div>
    </>
  );
}

function InvestigationView({
  profiles,
  selectedBehavior,
  setSelectedBehavior,
  investigation,
  detailLoading,
  openInvestigation,
  assistantQuestion,
  setAssistantQuestion,
  assistantResult,
  assistantLoading,
  askAssistant
}) {
  return (
    <>
      <section className="panel investigation-selector">
        <div>
          <div className="panel-kicker">PROFILE SELECTION</div>
          <h3>Choose a behaviour profile</h3>
          <p>Load the saved evidence report for a selected profile.</p>
        </div>
        <select
          value={selectedBehavior}
          onChange={e => setSelectedBehavior(e.target.value)}
        >
          {profiles.map(p => (
            <option key={p.behavior_id} value={p.behavior_id}>
              {p.behavior_id} ? {p.status}
            </option>
          ))}
        </select>
        <button
          className="refresh-button"
          onClick={() => openInvestigation(selectedBehavior)}
        >
          <FileSearch size={15} /> Load report
        </button>
      </section>

      {detailLoading ? (
        <div className="loading-panel">
          <div className="loader" />
          <p>Loading saved investigation...</p>
        </div>
      ) : investigation ? (
        <InvestigationReport report={investigation} />
      ) : (
        <div className="panel empty-investigation">
          <FileSearch size={30} />
          <h3>No investigation loaded</h3>
          <p>Select a profile and load its saved report.</p>
        </div>
      )}

      <AssistantPanel
        behaviorId={selectedBehavior}
        question={assistantQuestion}
        setQuestion={setAssistantQuestion}
        result={assistantResult}
        loading={assistantLoading}
        onSubmit={askAssistant}
      />
    </>
  );
}

function InvestigationReport({ report }) {
  const profile = report.profile || {};
  const examples = report.anomaly_examples || [];
  const knowledgeEvidence = report.knowledge_evidence || [];
  const distribution = report.dbscan_cluster_distribution || {};

  return (
    <div className="investigation-report">
      <section className="panel">
        <div className="panel-heading">
          <div>
            <div className="panel-kicker">SAVED INVESTIGATION REPORT</div>
            <h3>{profile.behavior_id || "Behaviour investigation"}</h3>
            <p>Evidence-led profile analysis</p>
          </div>
          {profile.status && <StateBadge status={profile.status} />}
        </div>

        <div className="investigation-metrics">
          <div>
            <span>Observations</span>
            <strong>{report.observation_count ?? profile.observations ?? "?"}</strong>
          </div>
          <div>
            <span>Anomaly count</span>
            <strong>{report.anomaly_count ?? "?"}</strong>
          </div>
          <div>
            <span>Profile version</span>
            <strong>{profile.version ?? "?"}</strong>
          </div>
        </div>

        {report.interpretation_warning && (
          <div className="snapshot-note">
            <AlertTriangle size={16} />
            {String(report.interpretation_warning)}
          </div>
        )}
        {report.data_boundary && (
          <p className="report-boundary">{String(report.data_boundary)}</p>
        )}
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <div className="panel-kicker">DBSCAN CONTEXT</div>
            <h3>Cluster distribution within investigation</h3>
            <p>Density-based grouping of this profile's observations</p>
          </div>
        </div>
        <DistributionTable
          data={Object.entries(distribution).map(([name, value]) => ({
            name: name === "-1" ? "Noise" : `Cluster ${name}`,
            connections: value
          }))}
        />
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <div className="panel-kicker">OBSERVATION EXAMPLES</div>
            <h3>Selected anomaly evidence</h3>
            <p>Examples included in the saved investigation report</p>
          </div>
        </div>
        {examples.length ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  {Object.keys(examples[0]).map(key => (
                    <th key={key}>{key.replaceAll("_", " ")}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {examples.map((row, i) => (
                  <tr key={i}>
                    {Object.values(row).map((value, j) => (
                      <td key={j}>
                        {typeof value === "object"
                          ? JSON.stringify(value)
                          : String(value ?? "?")}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="empty-cell">No anomaly examples were included in this report.</p>
        )}
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <div className="panel-kicker">KNOWLEDGE BASE</div>
            <h3>Saved supporting references</h3>
            <p>Cybersecurity knowledge associated with the investigation</p>
          </div>
        </div>
        {knowledgeEvidence.length ? (
          <div className="assistant-evidence-list">
            {knowledgeEvidence.map((item, index) => (
              <div className="assistant-evidence" key={item.chunk_id || index}>
                <div className="assistant-evidence-heading">
                  <strong>[{item.reference ?? index + 1}] {item.source || "Knowledge source"}</strong>
                  {item.similarity != null && (
                    <span>{(Number(item.similarity) * 100).toFixed(1)}% similarity</span>
                  )}
                </div>
                <div className="assistant-evidence-content">
                  <ReactMarkdown>{item.text || "No text available."}</ReactMarkdown>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <p className="empty-cell">No saved knowledge references are available.</p>
        )}
      </section>
    </div>
  );
}

function AssistantPanel({ behaviorId, question, setQuestion, result, loading, onSubmit }) {
  return (
    <section className="panel assistant-panel">
      <div className="panel-heading">
        <div>
          <div className="panel-kicker">AI-ASSISTED INVESTIGATION</div>
          <h3><BrainCircuit size={18} /> Investigation Assistant</h3>
          <p>Ask evidence-focused questions about the selected behaviour profile.</p>
        </div>
        <span className="panel-tag">PROFILE: {behaviorId}</span>
      </div>

      <div className="assistant-input-area">
        <label htmlFor="assistant-question">Investigator question</label>
        <textarea
          id="assistant-question"
          value={question}
          onChange={event => setQuestion(event.target.value)}
          placeholder="Example: Why is this behaviour profile isolated, and what evidence should an investigator examine?"
          rows={3}
          maxLength={2000}
        />
        <div className="assistant-submit-row">
          <span>{question.length}/2000 characters</span>
          <button
            className="refresh-button"
            onClick={onSubmit}
            disabled={loading || question.trim().length < 3}
          >
            {loading ? <RefreshCw size={15} className="spin" /> : <Send size={15} />}
            {loading ? "Analysing..." : "Ask assistant"}
          </button>
        </div>
      </div>

      {result?.error && (
        <div className="assistant-error">
          <AlertTriangle size={16} />
          <span>{result.error}</span>
        </div>
      )}

      {result && !result.error && (
        <div className="assistant-result">
          <div className="assistant-mode">
            <span className="status-dot" />
            {result.mode === "retrieval_only"
              ? "Retrieval-only mode ? LLM generation not configured"
              : "Retrieval and language-model generation enabled"}
          </div>

          {result.answer ? (
            <div className="assistant-answer">
              <h4>Assistant response</h4>
              <p>{result.answer}</p>
            </div>
          ) : (
            <div className="assistant-notice">
              <AlertTriangle size={16} />
              <div>
                <strong>Evidence retrieved; generated answer unavailable.</strong>
                <p>
                  The assistant has retrieved relevant knowledge sources. An LLM API
                  key is not currently configured, so no generated interpretation is
                  being presented. Review the evidence below directly.
                </p>
              </div>
            </div>
          )}

          {result.interpretation_warning && (
            <p className="assistant-warning">
              <AlertTriangle size={14} />
              {result.interpretation_warning}
            </p>
          )}

          <div className="assistant-evidence-title">
            <BookOpen size={16} />
            Retrieved evidence ({result.evidence_count ?? 0})
          </div>

          {result.evidence?.length ? (
            <div className="assistant-evidence-list">
              {result.evidence.map((item, index) => (
                <div className="assistant-evidence" key={item.chunk_id || index}>
                  <div className="assistant-evidence-heading">
                    <strong>[{item.reference ?? index + 1}] {item.source || "Knowledge source"}</strong>
                    {item.similarity != null && (
                      <span>{(Number(item.similarity) * 100).toFixed(1)}% similarity</span>
                    )}
                  </div>
                  <div className="assistant-evidence-content">
                    <ReactMarkdown>{item.text || "No text available."}</ReactMarkdown>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="empty-cell">No supporting evidence was retrieved.</p>
          )}
        </div>
      )}
    </section>
  );
}

export default App;
