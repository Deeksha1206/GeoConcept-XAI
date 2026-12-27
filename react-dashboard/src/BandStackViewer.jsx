
import { useEffect, useState } from 'react'

const API = 'http://127.0.0.1:8001/concept-band-previews'

const NAMES = [
  'B01','B02','B03','B04','B05','B06','B07',
  'B08','B8A','B09','B10','B11','B12'
]

const DESC = [
  'Coastal aerosol','Blue','Green','Red','Vegetation red edge 1',
  'Vegetation red edge 2','Vegetation red edge 3','Near infrared',
  'Narrow near infrared','Water vapour','Cirrus',
  'Short-wave infrared 1','Short-wave infrared 2'
]

const MODES = [
  ['true_color','True colour','B04 / B03 / B02'],
  ['false_color','False colour','B08 / B04 / B03'],
  ['swir','SWIR composite','B12 / B08 / B04'],
  ['ndvi','NDVI vegetation','(B08 - B04) / (B08 + B04)']
]

export default function BandStackViewer({ file }) {
  const [data,setData] = useState(null)
  const [selected,setSelected] = useState(3)
  const [mode,setMode] = useState('false_color')
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')

  useEffect(() => {
    let live = true

    if (!(file instanceof File)) {
      setData(null)
      setError('Please select the original uploaded 13-band TIFF.')
      return
    }

    async function load() {
      setBusy(true)
      setError('')

      try {
        const body = new FormData()
        body.append('file',file,file.name)

        const response = await fetch(API,{
          method:'POST',
          body
        })

        const result = await response.json()

        if (!response.ok) {
          throw new Error(result.detail || 'Preview request failed')
        }

        if (!result.bands || result.bands.length !== 13 ||
            !result.composites) {
          throw new Error('The backend did not return all visualizations.')
        }

        if (live) setData(result)

      } catch(e) {
        if (live) setError(e.message)
      } finally {
        if (live) setBusy(false)
      }
    }

    load()
    return () => { live = false }
  },[file])

  const band = data?.bands?.[selected]
  const composite = data?.composites?.[mode]
  const activeMode = MODES.find(m => m[0] === mode)

  return (
    <section className="panel" style={{marginTop:16}}>
      <div className="eyebrow">SPECTRAL-SPATIAL FINGERPRINT</div>
      <h3>13-band satellite visual explorer</h3>

      <p style={{color:'#9bb0c5',fontSize:12}}>
        Visualizations derived from the original multispectral TIFF.
        Display rendering does not alter model inputs.
      </p>

      {busy && <p>Rendering satellite fingerprint...</p>}
      {error && <div className="alert">{error}</div>}

      <h4>Satellite composite views</h4>

      <div style={{
        display:'grid',
        gridTemplateColumns:'repeat(auto-fit,minmax(145px,1fr))',
        gap:9
      }}>
        {MODES.map(([key,title,desc]) => (
          <button key={key} type="button"
            onClick={() => setMode(key)}
            style={{
              padding:12,
              borderRadius:9,
              textAlign:'left',
              border:mode===key?'1px solid #27c5bd':'1px solid #263b52',
              background:mode===key?'#123040':'#0b1828',
              color:'#e8f2fc',
              cursor:'pointer'
            }}>
            <b>{title}</b>
            <small style={{display:'block',color:'#9bb0c5',marginTop:5}}>
              {desc}
            </small>
          </button>
        ))}
      </div>

      {composite && (
        <div style={{
          display:'grid',
          gridTemplateColumns:'minmax(220px,400px) 1fr',
          gap:20,
          alignItems:'center',
          margin:'18px 0'
        }}>
          <img
            src={`data:image/png;base64,${composite.png_base64}`}
            alt={activeMode?.[1]}
            style={{
              width:'100%',
              aspectRatio:'1',
              objectFit:'contain',
              borderRadius:10,
              background:'#07111e'
            }}
          />
          <div>
            <div className="eyebrow">SELECTED COMPOSITE</div>
            <h2>{activeMode?.[1]}</h2>
            <p style={{color:'#9bb0c5'}}>{activeMode?.[2]}</p>
            <p style={{fontSize:12,color:'#9bb0c5'}}>
              {composite.description}
            </p>
          </div>
        </div>
      )}

      <h4>Individual spectral bands</h4>

      {band && (
        <div style={{
          display:'grid',
          gridTemplateColumns:'minmax(180px,280px) 1fr',
          gap:18,
          alignItems:'center',
          margin:'15px 0'
        }}>
          <img
            src={`data:image/png;base64,${band.png_base64}`}
            alt={band.name}
            style={{width:'100%',aspectRatio:'1',objectFit:'contain',
              borderRadius:10,background:'#07111e'}}
          />
          <div>
            <h2>{band.name}</h2>
            <p>{DESC[selected]}</p>
            <small>
              Display range: {band.display_min} – {band.display_max}
            </small>
          </div>
        </div>
      )}

      <div style={{
        display:'grid',
        gridTemplateColumns:'repeat(auto-fit,minmax(115px,1fr))',
        gap:9
      }}>
        {data?.bands?.map((b,i) => (
          <button key={b.name} type="button"
            onClick={() => setSelected(i)}
            style={{
              padding:8,
              borderRadius:9,
              textAlign:'left',
              border:selected===i?'1px solid #27c5bd':'1px solid #263b52',
              background:selected===i?'#123040':'#0b1828',
              color:'#e8f2fc',
              cursor:'pointer'
            }}>
            <img
              src={`data:image/png;base64,${b.png_base64}`}
              alt={b.name}
              style={{width:'100%',aspectRatio:'1',objectFit:'cover',
                borderRadius:5}}
            />
            <b style={{display:'block',marginTop:6}}>{NAMES[i]}</b>
            <small>{DESC[i]}</small>
          </button>
        ))}
      </div>

      {data && (
        <p style={{fontSize:11,color:'#8da5bc'}}>
          13 spectral channels · {data.width} × {data.height} pixels
        </p>
      )}
    </section>
  )
}
