import { useEffect, useRef, useState } from 'react'
import maplibregl from 'maplibre-gl'

const COLORS = { Low: '#4C8DA6', Moderate: '#F2D15B', High: '#F28C28', 'Very high': '#E5383B' }
const color = ['match', ['get', 'rating'], ...Object.entries(COLORS).flat(), '#6B7785']
const parse = (f) => (typeof f === 'string' ? JSON.parse(f) : f)

export default function App() {
  const box = useRef(null)
  const map = useRef(null)
  const [list, setList] = useState([])
  const [sel, setSel] = useState(null)
  const [is3d, set3d] = useState(false)
  const [past, setPast] = useState(false)
  const [ready, setReady] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const m = new maplibregl.Map({
      container: box.current, center: [75.2, 33.2], zoom: 10, maxPitch: 75,
      style: { version: 8,
        sources: { osm: { type: 'raster', tileSize: 256, attribution: '© OpenStreetMap contributors',
          tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'] } },
        layers: [{ id: 'osm', type: 'raster', source: 'osm' }] },
    })
    map.current = m
    m.addControl(new maplibregl.NavigationControl())
    m.on('error', (e) => setError(`Map error: ${e.error?.message || 'unknown'}`))
    const get = async (url) => {
      const r = await fetch(url)
      if (!r.ok) throw new Error(`${url} returned ${r.status}`)
      return r.json()
    }
    // the panel loads on its own, without waiting for the map
    const files = Promise.all([get('/segments.geojson'), get('/slides.geojson')])
    files.then(([data]) => {
      const sorted = [...data.features].sort((a, b) => b.properties.score - a.properties.score)
      setList(sorted)
      setSel(sorted[0])
    }).catch((e) => setError(`Could not load data: ${e.message}. Check web/public.`))
    m.on('load', async () => {
      try {
        const [data, slides] = await files
        m.addSource('dem', { type: 'raster-dem', encoding: 'terrarium', tileSize: 256, maxzoom: 14,
          tiles: ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'] })
        m.addSource('segments', { type: 'geojson', data })
        m.addSource('slides', { type: 'geojson', data: slides })
        m.addLayer({ id: 'selected', type: 'line', source: 'segments', filter: ['==', ['get', 'segment'], -1],
          paint: { 'line-color': '#000', 'line-width': 13 } })
        m.addLayer({ id: 'segments', type: 'line', source: 'segments',
          paint: { 'line-color': color, 'line-width': 7 } })
        m.addLayer({ id: 'slides', type: 'circle', source: 'slides', layout: { visibility: 'none' },
          paint: { 'circle-radius': 4, 'circle-color': '#7C3AED', 'circle-stroke-color': '#fff', 'circle-stroke-width': 1 } })
        m.on('click', 'segments', (e) =>
          setSel(data.features.find((f) => f.properties.segment === e.features[0].properties.segment)))
        setReady(true)
      } catch (e) {
        setError(`Could not draw the data: ${e.message}`)
      }
    })
    return () => m.remove()
  }, [])

  useEffect(() => {
    if (!ready) return
    map.current.setTerrain(is3d ? { source: 'dem', exaggeration: 1.3 } : null)
    map.current.easeTo({ pitch: is3d ? 65 : 0 })
  }, [is3d, ready])

  useEffect(() => {
    if (ready) map.current.setLayoutProperty('slides', 'visibility', past ? 'visible' : 'none')
  }, [past, ready])

  useEffect(() => {
    if (ready && sel) map.current.setFilter('selected', ['==', ['get', 'segment'], sel.properties.segment])
  }, [sel, ready])

  const choose = (f) => {
    setSel(f)
    const c = f.geometry.coordinates.flat(f.geometry.type === 'MultiLineString' ? 1 : 0)
    map.current?.flyTo({ center: c[Math.floor(c.length / 2)], zoom: 13 })
  }
  const p = sel?.properties
  const factors = p ? Object.entries(parse(p.factors)) : []
  const biggest = Math.max(...factors.map(([, v]) => Math.abs(v)), 0.001)

  return (
    <div className="app">
      <header>
        <h1>TerraX <span>Udhampur to Banihal</span></h1>
        <a href="#method">How it works</a>
      </header>
      <main>
        <section className="card view">
          <div className="bar">
            <button aria-pressed={!is3d} onClick={() => set3d(false)}>2D</button>
            <button aria-pressed={is3d} onClick={() => set3d(true)}>3D terrain</button>
            <button aria-pressed={past} onClick={() => setPast(!past)}>Past landslides</button>
          </div>
          {error && <p role="alert">{error}</p>}
          <div ref={box} className="map" />
          <div className="legend">
            {Object.entries(COLORS).map(([k, v]) => <span key={k}><i style={{ background: v }} />{k}</span>)}
          </div>
        </section>
        <aside className="card">
          {!p ? <p>Loading segments…</p> : <>
            <h2>Segment {p.segment}</h2>
            <p className="score" style={{ color: COLORS[p.rating] }}><b>{p.score}</b>/100, {p.rating}</p>
            <p className="muted">A relative index, not the chance of a landslide.</p>
            <h3>Why this score</h3>
            {factors.map(([name, v]) => (
              <div key={name} className="factor">
                <span>{name}</span><span className="muted">{v > 0 ? 'raises' : 'lowers'}</span>
                <div><i style={{ width: `${(Math.abs(v) / biggest) * 100}%`, background: v > 0 ? '#F97316' : '#60A5FA' }} /></div>
              </div>
            ))}
            <dl>
              <dt>Typical slope</dt><dd>{p.slope_deg}°</dd>
              <dt>Distance to river</dt><dd>{p.river_m} m</dd>
              <dt>Yearly rainfall</dt><dd>{p.rain_mm} mm</dd>
              <dt>Past slides within 250 m</dt><dd>{p.past_slides}</dd>
              <dt>Model agreement</dt><dd>{p.confidence}</dd>
            </dl>
            <h3>Highest rated segments</h3>
            {list.slice(0, 8).map((f) => (
              <button key={f.properties.segment} className="row" aria-pressed={f === sel} onClick={() => choose(f)}>
                <span>Segment {f.properties.segment}</span><span>{f.properties.score}</span>
              </button>
            ))}
          </>}
        </aside>
      </main>
      <section id="method" className="card">
        <h2>How it works</h2>
        <p>XGBoost models compare mapped landslides (Geological Survey of India) with other ground at similar distances from the road, using terrain, river distance and rainfall. On held-out spatial blocks the ROC-AUC was 0.72 ± 0.08.</p>
        <p>Ratings rank segments against each other: the top 10% are “Very high”. Past landslides shown on the map were used in training, so they do not prove accuracy.</p>
        <p><b>This shows where slopes are more susceptible, not when they will fail. A lower rating does not mean safe. Follow official traffic advisories.</b></p>
        <p className="muted">Data: GSI, Copernicus DEM, ESA WorldCover, CHIRPS v3, OpenStreetMap contributors.</p>
      </section>
    </div>
  )
}
