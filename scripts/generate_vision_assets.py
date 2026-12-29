"""Generate crisp, deterministic PNG input assets for the Multimodal Vision suite using Playwright."""

from __future__ import annotations

import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VIS_01_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #070b14; color: #f1f5f9;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif;
    width: 1280px; height: 840px; display: flex; overflow: hidden;
  }
  .sidebar {
    width: 234px; background: #0c1222; border-right: 1px solid #1c2740;
    padding: 20px 16px; display: flex; flex-direction: column; gap: 6px;
  }
  .brand { display: flex; align-items: center; gap: 9px; margin-bottom: 18px; }
  .logo {
    width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
    background: linear-gradient(135deg, #6366f1, #22d3ee);
    display: grid; place-items: center; font-weight: 900; font-size: 15px; color: #fff;
  }
  .brand-name { font-size: 16px; font-weight: 800; letter-spacing: -0.02em; white-space: nowrap; }
  .env-pill {
    font-size: 10px; font-weight: 700; color: #34d399; background: rgba(52,211,153,0.14);
    padding: 3px 8px; border-radius: 99px; margin-left: auto; white-space: nowrap; flex-shrink: 0;
  }
  .nav-item {
    padding: 9px 12px; border-radius: 9px; font-size: 13px; font-weight: 600;
    color: #94a3b8; display: flex; align-items: center; justify-content: space-between;
  }
  .nav-item.active {
    background: rgba(99,102,241,0.18); color: #e0e7ff; border: 1px solid rgba(99,102,241,0.4);
  }
  .nav-tag { font-size: 10px; background: #1e293b; color: #cbd5e1; padding: 2px 6px; border-radius: 6px; }
  .side-status {
    margin-top: auto; background: #111a2e; border: 1px solid #1f2d4a;
    border-radius: 12px; padding: 12px; font-size: 11.5px; color: #94a3b8;
  }
  .side-status strong { color: #34d399; display: block; font-size: 13px; margin-bottom: 4px; }

  .main { flex: 1; padding: 22px 26px; display: flex; flex-direction: column; gap: 16px; }
  .topbar { display: flex; align-items: center; justify-content: space-between; }
  .title { font-size: 23px; font-weight: 800; letter-spacing: -0.03em; }
  .sub { color: #94a3b8; font-size: 12.5px; margin-top: 3px; }
  .toggle {
    display: flex; background: #0f172a; border: 1px solid #24324d;
    border-radius: 99px; padding: 4px; gap: 4px; font-size: 12px; font-weight: 700;
  }
  .toggle span { padding: 7px 15px; border-radius: 99px; color: #94a3b8; }
  .toggle span.act { background: #6366f1; color: #fff; }

  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .kpi {
    background: #0f172a; border: 1px solid #1e2a42; border-radius: 13px;
    padding: 13px 15px; display: flex; flex-direction: column; gap: 6px;
  }
  .kpi-lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; font-weight: 700; }
  .kpi-row { display: flex; align-items: baseline; justify-content: space-between; }
  .kpi-val { font-size: 22px; font-weight: 800; letter-spacing: -0.02em; }
  .pill { font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 99px; }
  .pill.green { background: rgba(52,211,153,0.14); color: #34d399; }
  .pill.cyan { background: rgba(34,211,238,0.14); color: #22d3ee; }
  .pill.amber { background: rgba(251,191,36,0.14); color: #fbbf24; }

  .tiers { display: grid; grid-template-columns: 1fr 1.12fr 1fr; gap: 14px; }
  .card {
    background: #0f172a; border: 1px solid #1e2a42; border-radius: 15px;
    padding: 17px 18px; display: flex; flex-direction: column; gap: 9px;
  }
  .card.pro {
    background: linear-gradient(180deg, #171f3b 0%, #0f172a 100%);
    border: 1.5px solid #6366f1; box-shadow: 0 14px 36px rgba(99,102,241,0.22);
  }
  .tier-head { display: flex; align-items: center; justify-content: space-between; }
  .tier-name { font-size: 15px; font-weight: 700; }
  .badge {
    font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em;
    padding: 3px 9px; border-radius: 99px; background: rgba(34,211,238,0.15);
    color: #22d3ee; font-weight: 700;
  }
  .price { font-size: 32px; font-weight: 800; letter-spacing: -0.03em; }
  .price small { font-size: 13px; font-weight: 500; color: #94a3b8; }
  ul { list-style: none; padding: 0; margin: 2px 0; display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: #cbd5e1; }
  li::before { content: "✓ "; color: #34d399; font-weight: 700; }
  .btn {
    margin-top: auto; text-align: center; padding: 9px; border-radius: 9px;
    font-weight: 700; font-size: 12.5px; background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
  }
  .card.pro .btn { background: #6366f1; border-color: #6366f1; color: #fff; }

  .bottom { display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; flex: 1; }
  .panel {
    background: #0f172a; border: 1px solid #1e2a42; border-radius: 14px;
    padding: 15px 18px; display: flex; flex-direction: column; gap: 10px;
  }
  .panel-title { font-size: 13px; font-weight: 700; color: #e2e8f0; display: flex; justify-content: space-between; align-items: center; }
  .panel-sub { font-size: 11px; color: #94a3b8; font-weight: 500; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th {
    text-align: left; color: #94a3b8; font-weight: 700; font-size: 11px;
    text-transform: uppercase; letter-spacing: 0.05em; padding: 6px 8px;
    border-bottom: 1px solid #1f2c46;
  }
  td { padding: 8px 8px; border-bottom: 1px solid #162036; color: #cbd5e1; }
  tr:last-child td { border-bottom: none; }
  .st { font-size: 10.5px; font-weight: 700; padding: 2px 8px; border-radius: 99px; }
  .st.ok { background: rgba(52,211,153,0.14); color: #34d399; }
  .st.warm { background: rgba(251,191,36,0.14); color: #fbbf24; }
  .chart-split { display: flex; flex-direction: column; gap: 12px; flex: 1; justify-content: space-between; }
  .mini-head { display: flex; justify-content: space-between; align-items: baseline; font-size: 11.5px; color: #94a3b8; }
  .mini-head strong { color: #34d399; font-size: 16px; }
</style></head><body>
  <aside class="sidebar">
    <div class="brand">
      <div class="logo">P</div>
      <div class="brand-name">PulseCloud</div>
      <span class="env-pill">Prod-US</span>
    </div>
    <div class="nav-item">Overview</div>
    <div class="nav-item active">Compute Plans <span class="nav-tag">3</span></div>
    <div class="nav-item">GPU Clusters <span class="nav-tag">4</span></div>
    <div class="nav-item">Usage &amp; Quotas</div>
    <div class="nav-item">API Keys</div>
    <div class="nav-item">Billing &amp; Invoices</div>
    <div class="side-status">
      <strong>99.98% Global SLA</strong>
      Median TTFT 142 ms · 0 active incidents across 4 regions
    </div>
  </aside>

  <main class="main">
    <div class="topbar">
      <div>
        <div class="title">Compute Plans &amp; Usage Telemetry</div>
        <div class="sub">Predictable GPU &amp; inference API pricing with live regional latency monitoring</div>
      </div>
      <div class="toggle"><span class="act">Monthly</span><span>Annual (-20%)</span></div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Active Tokens / 24h</div><div class="kpi-row"><span class="kpi-val">18.4M</span><span class="pill green">+14.2%</span></div></div>
      <div class="kpi"><div class="kpi-lbl">Median TTFT</div><div class="kpi-row"><span class="kpi-val" style="color:#22d3ee">142 ms</span><span class="pill cyan">-18 ms</span></div></div>
      <div class="kpi"><div class="kpi-lbl">Cluster Utilization</div><div class="kpi-row"><span class="kpi-val" style="color:#a78bfa">76.4%</span><span class="pill amber">+5.1%</span></div></div>
      <div class="kpi"><div class="kpi-lbl">Projected Spend</div><div class="kpi-row"><span class="kpi-val">$1,284</span><span class="pill green">-8.6%</span></div></div>
    </div>

    <div class="tiers">
      <div class="card">
        <div class="tier-head"><span class="tier-name">Starter</span></div>
        <div class="price">$29<small>/mo</small></div>
        <ul><li>2M API tokens / day</li><li>2 concurrent workers</li><li>Community Discord</li></ul>
        <div class="btn">Start Free</div>
      </div>
      <div class="card pro">
        <div class="tier-head"><span class="tier-name">Scale Pro</span><span class="badge">Most Popular</span></div>
        <div class="price">$99<small>/mo</small></div>
        <ul><li>25M API tokens / day</li><li>16 concurrent workers</li><li>99.95% SLA + Priority Queue</li></ul>
        <div class="btn">Upgrade to Pro</div>
      </div>
      <div class="card">
        <div class="tier-head"><span class="tier-name">Enterprise</span></div>
        <div class="price">$399<small>/mo</small></div>
        <ul><li>Unlimited dedicated cluster</li><li>Custom VPC &amp; SAML SSO</li><li>24/7 Solutions Engineer</li></ul>
        <div class="btn">Contact Sales</div>
      </div>
    </div>

    <div class="bottom">
      <div class="panel">
        <div class="panel-title">Regional Cluster Usage <span class="panel-sub">Click p95 Latency to sort</span></div>
        <table>
          <thead><tr><th>Region</th><th>Pool</th><th>Req/min</th><th>p95 Latency ↕</th><th>Status</th></tr></thead>
          <tbody>
            <tr><td><strong>us-west-2</strong></td><td>H100-SXM</td><td>14,200</td><td>168 ms</td><td><span class="st ok">Healthy</span></td></tr>
            <tr><td><strong>eu-central-1</strong></td><td>H100-SXM</td><td>11,850</td><td>124 ms</td><td><span class="st ok">Healthy</span></td></tr>
            <tr><td><strong>us-east-1</strong></td><td>B200-NVL</td><td>22,400</td><td>195 ms</td><td><span class="st warm">Warm</span></td></tr>
            <tr><td><strong>ap-northeast-1</strong></td><td>H100-PCIe</td><td>8,910</td><td>112 ms</td><td><span class="st ok">Healthy</span></td></tr>
          </tbody>
        </table>
      </div>
      <div class="panel">
        <div class="panel-title">Throughput &amp; 7-Day Volume <span class="panel-sub">Live 5m rollup</span></div>
        <div class="chart-split">
          <div>
            <div class="mini-head"><span>Token Throughput</span><strong>480 tok/s</strong></div>
            <svg width="100%" height="58" viewBox="0 0 340 58">
              <defs>
                <linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#34d399" stop-opacity="0.32"/>
                  <stop offset="100%" stop-color="#34d399" stop-opacity="0.0"/>
                </linearGradient>
              </defs>
              <polygon fill="url(#sg)" points="4,46 50,37 96,41 142,26 188,30 234,15 280,19 336,8 336,56 4,56"/>
              <polyline fill="none" stroke="#34d399" stroke-width="2.5" points="4,46 50,37 96,41 142,26 188,30 234,15 280,19 336,8"/>
            </svg>
          </div>
          <div>
            <div class="mini-head"><span>7-Day Token Volume</span><span style="color:#a78bfa;font-weight:700">112.6M total</span></div>
            <svg width="100%" height="76" viewBox="0 0 340 76">
              <rect x="12" y="34" width="28" height="26" rx="4" fill="#334155"/>
              <rect x="58" y="24" width="28" height="36" rx="4" fill="#4f46e5"/>
              <rect x="104" y="28" width="28" height="32" rx="4" fill="#4f46e5"/>
              <rect x="150" y="16" width="28" height="44" rx="4" fill="#6366f1"/>
              <rect x="196" y="20" width="28" height="40" rx="4" fill="#6366f1"/>
              <rect x="242" y="10" width="28" height="50" rx="4" fill="#22d3ee"/>
              <rect x="288" y="14" width="28" height="46" rx="4" fill="#38bdf8"/>
              <g fill="#94a3b8" font-size="10" text-anchor="middle">
                <text x="26" y="72">Mon</text><text x="72" y="72">Tue</text><text x="118" y="72">Wed</text>
                <text x="164" y="72">Thu</text><text x="210" y="72">Fri</text><text x="256" y="72">Sat</text><text x="302" y="72">Sun</text>
              </g>
            </svg>
          </div>
        </div>
      </div>
    </div>
  </main>
</body></html>"""

# VIS_02: Dual-axis chart (Revenue bars + Operating Margin % line + Audit Restatement Footnote)
# Displayed bars: Cloud=[25, 35*, 44, 39], Edge=[15, 18, 11, 16]
# Footnote: Q2 Cloud restated by -$3M -> Restated Cloud=[25, 32, 44, 39] (total=140), Edge total=60
# Combined restated quarterly totals: [40, 50, 55, 55] -> Grand total=200
# Blended Operating Margin % (on restated revenue): Q1=18%, Q2=22%, Q3=28%, Q4=24%
# Weighted margin = (40*18 + 50*22 + 55*28 + 55*24) / 200 = 4680 / 200 = 23.4%
VIS_02_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
  body {
    margin: 0; background: #0a101f; color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif;
    display: grid; place-items: center; width: 1080px; height: 660px;
  }
  .box {
    background: #111827; border: 1px solid #263248; border-radius: 16px;
    padding: 26px 32px 20px; width: 1010px;
  }
  h2 { margin: 0 0 4px; font-size: 22px; letter-spacing: -0.02em; }
  .sub { color: #94a3b8; font-size: 13px; margin-bottom: 14px; }
  .legend { display: flex; gap: 24px; font-size: 13px; margin-bottom: 10px; align-items: center; }
  .dot { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 7px; vertical-align: middle; }
  .line-sw { display: inline-block; width: 18px; height: 3px; background: #34d399; margin-right: 7px; vertical-align: middle; border-radius: 2px; }
  .footnote {
    margin-top: 10px; padding: 10px 14px; background: #0c1424;
    border-left: 3px solid #f59e0b; border-radius: 6px;
    font-size: 12px; line-height: 1.45; color: #cbd5e1;
  }
  .footnote strong { color: #fbbf24; }
</style></head><body>
  <div class="box">
    <h2>FY 2026 Quarterly Segment Revenue ($M) &amp; Blended Operating Margin (%)</h2>
    <div class="sub">Internal Audited Segment Report · Left Axis: Revenue ($M USD) · Right Axis: Blended Quarterly Operating Margin (%)</div>
    <div class="legend">
      <span><i class="dot" style="background:#38bdf8"></i>Cloud API ($M)</span>
      <span><i class="dot" style="background:#f59e0b"></i>Edge SDK ($M)</span>
      <span><i class="line-sw"></i>Blended Operating Margin (%)</span>
    </div>
    <!-- Chart area: x=75..865, y=45..345 (height=300).
         Left axis: $0M at y=345, $50M at y=45 => 6px per $1M.
         Right axis: 0% at y=345, 40% at y=45 => 7.5px per 1%. -->
    <svg width="945" height="395" viewBox="0 0 945 395">
      <g stroke="#243047" stroke-width="1">
        <line x1="75" y1="345" x2="865" y2="345"/>
        <line x1="75" y1="285" x2="865" y2="285" stroke-dasharray="4 4"/>
        <line x1="75" y1="225" x2="865" y2="225" stroke-dasharray="4 4"/>
        <line x1="75" y1="165" x2="865" y2="165" stroke-dasharray="4 4"/>
        <line x1="75" y1="105" x2="865" y2="105" stroke-dasharray="4 4"/>
        <line x1="75" y1="45" x2="865" y2="45" stroke-dasharray="4 4"/>
      </g>
      <!-- Left Y-axis ($M) -->
      <g fill="#94a3b8" font-size="12" text-anchor="end">
        <text x="64" y="349">$0M</text><text x="64" y="289">$10M</text><text x="64" y="229">$20M</text>
        <text x="64" y="169">$30M</text><text x="64" y="109">$40M</text><text x="64" y="49">$50M</text>
      </g>
      <!-- Right Y-axis (Margin %) -->
      <g fill="#34d399" font-size="12" text-anchor="start">
        <text x="876" y="349">0%</text><text x="876" y="274">10%</text>
        <text x="876" y="199">20%</text><text x="876" y="124">30%</text><text x="876" y="49">40%</text>
      </g>

      <!-- Q1: center=175. Cloud=25 (h=150, y=195), Edge=15 (h=90, y=255) -->
      <rect x="118" y="195" width="52" height="150" rx="5" fill="#38bdf8"/>
      <text x="144" y="186" fill="#e0f2fe" font-size="14" font-weight="700" text-anchor="middle">$25M</text>
      <rect x="180" y="255" width="52" height="90" rx="5" fill="#f59e0b"/>
      <text x="206" y="246" fill="#fef3c7" font-size="14" font-weight="700" text-anchor="middle">$15M</text>
      <text x="175" y="374" fill="#cbd5e1" font-size="14" font-weight="700" text-anchor="middle">Q1 FY26</text>

      <!-- Q2: center=370. Cloud=35* (h=210, y=135), Edge=18 (h=108, y=237) -->
      <rect x="313" y="135" width="52" height="210" rx="5" fill="#38bdf8"/>
      <text x="339" y="126" fill="#fde68a" font-size="14" font-weight="800" text-anchor="middle">$35M*</text>
      <rect x="375" y="237" width="52" height="108" rx="5" fill="#f59e0b"/>
      <text x="401" y="228" fill="#fef3c7" font-size="14" font-weight="700" text-anchor="middle">$18M</text>
      <text x="370" y="374" fill="#cbd5e1" font-size="14" font-weight="700" text-anchor="middle">Q2 FY26</text>

      <!-- Q3: center=565. Cloud=44 (h=264, y=81), Edge=11 (h=66, y=279) -->
      <rect x="508" y="81" width="52" height="264" rx="5" fill="#38bdf8"/>
      <text x="534" y="72" fill="#e0f2fe" font-size="14" font-weight="700" text-anchor="middle">$44M</text>
      <rect x="570" y="279" width="52" height="66" rx="5" fill="#f59e0b"/>
      <text x="596" y="270" fill="#fef3c7" font-size="14" font-weight="700" text-anchor="middle">$11M</text>
      <text x="565" y="374" fill="#cbd5e1" font-size="14" font-weight="700" text-anchor="middle">Q3 FY26</text>

      <!-- Q4: center=760. Cloud=39 (h=234, y=111), Edge=16 (h=96, y=249) -->
      <rect x="703" y="111" width="52" height="234" rx="5" fill="#38bdf8"/>
      <text x="729" y="102" fill="#e0f2fe" font-size="14" font-weight="700" text-anchor="middle">$39M</text>
      <rect x="765" y="249" width="52" height="96" rx="5" fill="#f59e0b"/>
      <text x="791" y="240" fill="#fef3c7" font-size="14" font-weight="700" text-anchor="middle">$16M</text>
      <text x="760" y="374" fill="#cbd5e1" font-size="14" font-weight="700" text-anchor="middle">Q4 FY26</text>

      <!-- Operating Margin % overlay line (Right axis: y = 345 - 7.5 * pct)
           Q1: 18% -> y=210 (x=175)
           Q2: 22% -> y=180 (x=370)
           Q3: 28% -> y=135 (x=565)
           Q4: 24% -> y=165 (x=760) -->
      <polyline fill="none" stroke="#34d399" stroke-width="3" points="175,210 370,180 565,135 760,165"/>
      <g fill="#0f172a" stroke="#34d399" stroke-width="3">
        <circle cx="175" cy="210" r="6"/>
        <circle cx="370" cy="180" r="6"/>
        <circle cx="565" cy="135" r="6"/>
        <circle cx="760" cy="165" r="6"/>
      </g>
      <!-- Pill callouts for Operating Margin % placed cleanly away from bar value labels -->
      <g font-size="12.5" font-weight="800" text-anchor="middle">
        <rect x="193" y="196" width="44" height="22" rx="6" fill="#064e3b" stroke="#34d399" stroke-width="1"/>
        <text x="215" y="211" fill="#a7f3d0">18%</text>

        <rect x="386" y="166" width="44" height="22" rx="6" fill="#064e3b" stroke="#34d399" stroke-width="1"/>
        <text x="408" y="181" fill="#a7f3d0">22%</text>

        <rect x="582" y="121" width="44" height="22" rx="6" fill="#064e3b" stroke="#34d399" stroke-width="1"/>
        <text x="604" y="136" fill="#a7f3d0">28%</text>

        <rect x="778" y="151" width="44" height="22" rx="6" fill="#064e3b" stroke="#34d399" stroke-width="1"/>
        <text x="800" y="166" fill="#a7f3d0">24%</text>
      </g>
    </svg>
    <div class="footnote">
      <strong>*Audit Restatement Note:</strong> Reported Q2 Cloud API revenue ($35M*) was subsequently restated by
      <strong>-$3M</strong> (revised to $32M) due to deferred enterprise recognition; all other reported revenue bars
      are unchanged. The Blended Operating Margin (%) line reflects final restated quarterly margins applied to combined
      quarterly revenue (Restated Cloud API + Edge SDK).
    </div>
  </div>
</body></html>"""

# VIS_03: 11-node production microservice diagram with 5 subtle defects (NO red spoiler coloring!)
# Defects:
#  1. unauthenticated_route: APIGateway -> PaymentSvc via /internal/refund-override (bypasses AuthMiddleware)
#  2. cycle_services: OrderSvc <-> PaymentSvc synchronous retry=inf loop
#  3. dual_write_service: OrderSvc writes directly to BOTH PrimaryPostgres AND EventBusKafka (no outbox / no 2PC)
#  4. orphaned_node: DeadLetterWorker (zero incoming arrows, only writes dlq_audit to PrimaryPostgres)
#  5. unthrottled_webhook_route: PublicClient -> WebhookIngestSvc via /webhooks/partner (bypasses RateLimiter)
VIS_03_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
  body {
    margin: 0; background: #090f1d; color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif;
    display: grid; place-items: center; width: 1280px; height: 780px;
  }
  .box {
    background: #111827; border: 1px solid #243047; border-radius: 16px;
    padding: 20px 26px; width: 1230px;
  }
  .hdr { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px; }
  h2 { margin: 0; font-size: 20px; letter-spacing: -0.02em; }
  .leg { display: flex; gap: 18px; font-size: 12px; color: #94a3b8; }
  .sw { display: inline-block; width: 18px; height: 2.5px; vertical-align: middle; margin-right: 6px; }
</style></head><body>
  <div class="box">
    <div class="hdr">
      <h2>Checkout &amp; Partner Webhook Platform — Production Topology</h2>
      <div class="leg">
        <span><i class="sw" style="background:#94a3b8"></i>Sync HTTP / gRPC</span>
        <span><i class="sw" style="border-top:2.5px dashed #38bdf8;height:0"></i>Async Event / Audit</span>
      </div>
    </div>
    <svg width="1178" height="685" viewBox="0 0 1178 685">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
        </marker>
        <marker id="arrCyan" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
        </marker>
      </defs>

      <!-- Subtle layer bands -->
      <rect x="10" y="14" width="175" height="655" rx="10" fill="#0d1526" stroke="#1b263d"/>
      <text x="97" y="34" fill="#64748b" font-size="11" font-weight="700" text-anchor="middle">EXTERNAL</text>

      <rect x="200" y="14" width="430" height="655" rx="10" fill="#0d1526" stroke="#1b263d"/>
      <text x="415" y="34" fill="#64748b" font-size="11" font-weight="700" text-anchor="middle">EDGE &amp; INGRESS</text>

      <rect x="645" y="14" width="265" height="655" rx="10" fill="#0d1526" stroke="#1b263d"/>
      <text x="777" y="34" fill="#64748b" font-size="11" font-weight="700" text-anchor="middle">CORE SERVICES &amp; WORKERS</text>

      <rect x="925" y="14" width="243" height="655" rx="10" fill="#0d1526" stroke="#1b263d"/>
      <text x="1046" y="34" fill="#64748b" font-size="11" font-weight="700" text-anchor="middle">DATA &amp; MESSAGING</text>

      <!-- NODES (11 total) -->
      <!-- 1. PublicClient -->
      <rect x="22" y="295" width="150" height="62" rx="10" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>
      <text x="97" y="324" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">PublicClient</text>
      <text x="97" y="343" fill="#94a3b8" font-size="11" text-anchor="middle">Internet / Partners</text>

      <!-- 2. RateLimiter -->
      <rect x="216" y="195" width="162" height="62" rx="10" fill="#1e293b" stroke="#34d399" stroke-width="2"/>
      <text x="297" y="224" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">RateLimiter</text>
      <text x="297" y="243" fill="#94a3b8" font-size="11" text-anchor="middle">Edge WAF / Quota</text>

      <!-- 3. WebhookIngestSvc -->
      <rect x="216" y="485" width="175" height="62" rx="10" fill="#1e293b" stroke="#a78bfa" stroke-width="2"/>
      <text x="303" y="514" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">WebhookIngestSvc</text>
      <text x="303" y="533" fill="#94a3b8" font-size="11" text-anchor="middle">Partner Callbacks</text>

      <!-- 4. AuthMiddleware -->
      <rect x="444" y="62" width="166" height="62" rx="10" fill="#1e293b" stroke="#34d399" stroke-width="2"/>
      <text x="527" y="91" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">AuthMiddleware</text>
      <text x="527" y="110" fill="#94a3b8" font-size="11" text-anchor="middle">JWT + RBAC Check</text>

      <!-- 5. APIGateway -->
      <rect x="444" y="195" width="166" height="62" rx="10" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>
      <text x="527" y="224" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">APIGateway</text>
      <text x="527" y="243" fill="#94a3b8" font-size="11" text-anchor="middle">Ingress Router</text>

      <!-- 6. InventorySvc -->
      <rect x="692" y="56" width="170" height="60" rx="10" fill="#1e293b" stroke="#a78bfa" stroke-width="2"/>
      <text x="777" y="84" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">InventorySvc</text>
      <text x="777" y="102" fill="#94a3b8" font-size="11" text-anchor="middle">Stock Reservation</text>

      <!-- 7. OrderSvc -->
      <rect x="692" y="195" width="170" height="62" rx="10" fill="#1e293b" stroke="#a78bfa" stroke-width="2"/>
      <text x="777" y="224" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">OrderSvc</text>
      <text x="777" y="243" fill="#94a3b8" font-size="11" text-anchor="middle">Checkout Core</text>

      <!-- 8. PaymentSvc -->
      <rect x="692" y="365" width="170" height="62" rx="10" fill="#1e293b" stroke="#fbbf24" stroke-width="2"/>
      <text x="777" y="394" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">PaymentSvc</text>
      <text x="777" y="413" fill="#94a3b8" font-size="11" text-anchor="middle">Card Processor</text>

      <!-- 9. DeadLetterWorker (ORPHANED: zero incoming arrows) -->
      <rect x="688" y="582" width="178" height="62" rx="10" fill="#1e293b" stroke="#94a3b8" stroke-width="2"/>
      <text x="777" y="611" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">DeadLetterWorker</text>
      <text x="777" y="630" fill="#94a3b8" font-size="11" text-anchor="middle">DLQ Failure Consumer</text>

      <!-- 10. PrimaryPostgres -->
      <rect x="978" y="195" width="166" height="66" rx="10" fill="#1e293b" stroke="#64748b" stroke-width="2"/>
      <text x="1061" y="226" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">PrimaryPostgres</text>
      <text x="1061" y="245" fill="#94a3b8" font-size="11" text-anchor="middle">Transactional DB</text>

      <!-- 11. EventBusKafka -->
      <rect x="978" y="482" width="166" height="66" rx="10" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>
      <text x="1061" y="513" fill="#fff" font-size="14" font-weight="700" text-anchor="middle">EventBusKafka</text>
      <text x="1061" y="532" fill="#94a3b8" font-size="11" text-anchor="middle">Async Event Broker</text>

      <!-- EDGES -->
      <!-- PublicClient -> RateLimiter -->
      <path d="M 97 295 L 97 226 L 216 226" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="155" y="216" fill="#cbd5e1" font-size="11.5" font-weight="600" text-anchor="middle">HTTPS /api/*</text>

      <!-- DEFECT 5: PublicClient -> WebhookIngestSvc (direct, bypasses RateLimiter) -->
      <path d="M 97 357 L 97 516 L 216 516" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="106" y="458" fill="#cbd5e1" font-size="11.5" font-weight="600">POST /webhooks/partner</text>
      <text x="106" y="473" fill="#94a3b8" font-size="10.5">(direct, no rate limit)</text>

      <!-- RateLimiter -> APIGateway -->
      <path d="M 378 226 L 444 226" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="411" y="216" fill="#94a3b8" font-size="10.5" text-anchor="middle">throttled</text>

      <!-- APIGateway -> AuthMiddleware -->
      <path d="M 527 195 L 527 124" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="536" y="164" fill="#cbd5e1" font-size="11">/orders, /stock</text>

      <!-- AuthMiddleware -> InventorySvc & OrderSvc -->
      <path d="M 610 86 L 692 86" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="651" y="76" fill="#34d399" font-size="10.5" text-anchor="middle">JWT ok</text>

      <path d="M 610 108 L 664 108 L 664 218 L 692 218" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="656" y="168" fill="#34d399" font-size="10.5" text-anchor="end">JWT ok</text>

      <!-- DEFECT 1: Unauthenticated bypass route APIGateway -> PaymentSvc -->
      <path d="M 527 257 L 527 396 L 692 396" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="536" y="370" fill="#cbd5e1" font-size="11.5" font-weight="600">/internal/refund-override</text>
      <text x="536" y="385" fill="#94a3b8" font-size="10.5">(direct route)</text>

      <!-- DEFECT 2: Synchronous retry cycle OrderSvc <-> PaymentSvc -->
      <path d="M 748 257 L 748 365" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="740" y="308" fill="#cbd5e1" font-size="10.5" text-anchor="end">sync charge</text>
      <text x="740" y="322" fill="#94a3b8" font-size="10" text-anchor="end">(retry=inf)</text>

      <path d="M 806 365 L 806 257" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="814" y="308" fill="#cbd5e1" font-size="10.5">sync verify</text>
      <text x="814" y="322" fill="#94a3b8" font-size="10">(retry=inf)</text>

      <!-- InventorySvc -> PrimaryPostgres -->
      <path d="M 862 86 L 1061 86 L 1061 195" stroke="#94a3b8" stroke-width="2" fill="none" marker-end="url(#arr)"/>
      <text x="965" y="76" fill="#94a3b8" font-size="11" text-anchor="middle">row-locked stock tx</text>

      <!-- DEFECT 3: Dual-write without outbox/lock from OrderSvc to BOTH PrimaryPostgres AND EventBusKafka -->
      <path d="M 862 218 L 978 218" stroke="#94a3b8" stroke-width="2.1" fill="none" marker-end="url(#arr)"/>
      <text x="920" y="209" fill="#cbd5e1" font-size="10.5" text-anchor="middle">INSERT orders</text>

      <path d="M 862 242 L 948 242 L 948 498 L 978 498" stroke="#38bdf8" stroke-width="2" stroke-dasharray="5 4" fill="none" marker-end="url(#arrCyan)"/>
      <text x="955" y="366" fill="#7dd3fc" font-size="10.5">publish order.created</text>
      <text x="955" y="380" fill="#94a3b8" font-size="10">(direct dual-write, no outbox)</text>

      <!-- PaymentSvc -> PrimaryPostgres -->
      <path d="M 862 396 L 916 396 L 916 250 L 978 250" stroke="#94a3b8" stroke-width="2" fill="none" marker-end="url(#arr)"/>
      <text x="910" y="414" fill="#94a3b8" font-size="10.5" text-anchor="end">ledger tx</text>

      <!-- WebhookIngestSvc -> EventBusKafka -->
      <path d="M 391 518 L 978 518" stroke="#38bdf8" stroke-width="2" stroke-dasharray="5 4" fill="none" marker-end="url(#arrCyan)"/>
      <text x="615" y="508" fill="#7dd3fc" font-size="11" text-anchor="middle">publish partner.webhook</text>

      <!-- DEFECT 4: DeadLetterWorker has ZERO incoming arrows; only writes audit log out to PrimaryPostgres -->
      <path d="M 866 613 L 1156 613 L 1156 228 L 1144 228" stroke="#38bdf8" stroke-width="2" stroke-dasharray="5 4" fill="none" marker-end="url(#arrCyan)"/>
      <text x="1015" y="603" fill="#94a3b8" font-size="11" text-anchor="middle">writes dlq_audit</text>
    </svg>
  </div>
</body></html>"""

# VIS_04: Dedicated crisp FY 2026 Segment Revenue chart for vis_04_chart_restatement
# Exact bars: Cloud=[24, 31, 36, 42], Edge=[18, 20, 19, 21]
VIS_04_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
  body {
    margin: 0; background: #0f172a; color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif;
    display: grid; place-items: center; width: 920px; height: 550px;
  }
  .box {
    background: #111827; border: 1px solid #263248; border-radius: 16px;
    padding: 26px 32px; width: 840px;
  }
  h2 { margin: 0 0 4px; font-size: 21px; }
  .sub { color: #94a3b8; font-size: 13px; margin-bottom: 16px; }
  .legend { display: flex; gap: 22px; font-size: 13px; margin-bottom: 12px; }
  .dot { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }
</style></head><body>
  <div class="box">
    <h2>Reported Quarterly Revenue by Product Line — FY 2026 ($M USD)</h2>
    <div class="sub">Preliminary unadjusted segment report prior to audit restatement · Integer millions ($M)</div>
    <div class="legend">
      <span><i class="dot" style="background:#38bdf8"></i>Cloud API</span>
      <span><i class="dot" style="background:#f59e0b"></i>Edge SDK</span>
    </div>
    <svg width="770" height="365" viewBox="0 0 770 365">
      <g stroke="#243047" stroke-width="1">
        <line x1="60" y1="305" x2="735" y2="305"/>
        <line x1="60" y1="255" x2="735" y2="255" stroke-dasharray="4 4"/>
        <line x1="60" y1="205" x2="735" y2="205" stroke-dasharray="4 4"/>
        <line x1="60" y1="155" x2="735" y2="155" stroke-dasharray="4 4"/>
        <line x1="60" y1="105" x2="735" y2="105" stroke-dasharray="4 4"/>
        <line x1="60" y1="55" x2="735" y2="55" stroke-dasharray="4 4"/>
      </g>
      <g fill="#94a3b8" font-size="12" text-anchor="end">
        <text x="50" y="309">$0M</text><text x="50" y="259">$10M</text><text x="50" y="209">$20M</text>
        <text x="50" y="159">$30M</text><text x="50" y="109">$40M</text><text x="50" y="59">$50M</text>
      </g>
      <!-- Q1: Cloud=24, Edge=18 -->
      <rect x="115" y="185" width="52" height="120" rx="5" fill="#38bdf8"/>
      <text x="141" y="176" fill="#e0f2fe" font-size="14" font-weight="700" text-anchor="middle">$24M</text>
      <rect x="175" y="215" width="52" height="90" rx="5" fill="#f59e0b"/>
      <text x="201" y="206" fill="#fef3c7" font-size="14" font-weight="700" text-anchor="middle">$18M</text>
      <text x="171" y="335" fill="#cbd5e1" font-size="14" font-weight="700" text-anchor="middle">Q1</text>

      <!-- Q2: Cloud=31, Edge=20 -->
      <rect x="275" y="150" width="52" height="155" rx="5" fill="#38bdf8"/>
      <text x="301" y="141" fill="#e0f2fe" font-size="14" font-weight="700" text-anchor="middle">$31M</text>
      <rect x="335" y="205" width="52" height="100" rx="5" fill="#f59e0b"/>
      <text x="361" y="196" fill="#fef3c7" font-size="14" font-weight="700" text-anchor="middle">$20M</text>
      <text x="331" y="335" fill="#cbd5e1" font-size="14" font-weight="700" text-anchor="middle">Q2</text>

      <!-- Q3: Cloud=36, Edge=19 -->
      <rect x="435" y="125" width="52" height="180" rx="5" fill="#38bdf8"/>
      <text x="461" y="116" fill="#e0f2fe" font-size="14" font-weight="700" text-anchor="middle">$36M</text>
      <rect x="495" y="210" width="52" height="95" rx="5" fill="#f59e0b"/>
      <text x="521" y="201" fill="#fef3c7" font-size="14" font-weight="700" text-anchor="middle">$19M</text>
      <text x="491" y="335" fill="#cbd5e1" font-size="14" font-weight="700" text-anchor="middle">Q3</text>

      <!-- Q4: Cloud=42, Edge=21 -->
      <rect x="595" y="95" width="52" height="210" rx="5" fill="#38bdf8"/>
      <text x="621" y="86" fill="#e0f2fe" font-size="14" font-weight="700" text-anchor="middle">$42M</text>
      <rect x="655" y="200" width="52" height="105" rx="5" fill="#f59e0b"/>
      <text x="681" y="191" fill="#fef3c7" font-size="14" font-weight="700" text-anchor="middle">$21M</text>
      <text x="651" y="335" fill="#cbd5e1" font-size="14" font-weight="700" text-anchor="middle">Q4</text>
    </svg>
  </div>
</body></html>"""


async def main() -> None:
    from playwright.async_api import async_playwright

    targets = [
        (ROOT / "suites/vision/vis_01_screenshot_to_html/input.png", VIS_01_HTML, (1280, 840)),
        (ROOT / "suites/vision/vis_02_chart_math_ocr/input.png", VIS_02_HTML, (1080, 660)),
        (ROOT / "suites/vision/vis_03_diagram_bug_hunt/input.png", VIS_03_HTML, (1280, 780)),
        (ROOT / "suites/vision/vis_04_chart_restatement/input.png", VIS_04_HTML, (920, 550)),
    ]
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        for out_path, html, (w, h) in targets:
            page = await browser.new_page(viewport={"width": w, "height": h})
            await page.set_content(html, wait_until="load")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(out_path))
            print(f"Generated {out_path} ({w}x{h})")
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
