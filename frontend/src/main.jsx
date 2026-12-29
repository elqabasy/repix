import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

function App() {
  const canvasRef = useRef(null);
  const [imageUrl, setImageUrl] = useState('');
  const [resultUrl, setResultUrl] = useState('');
  const [method, setMethod] = useState('tv');
  const [brushSize, setBrushSize] = useState(24);
  const [drawing, setDrawing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('Upload an image, then paint over the area to remove.');
  const [metrics, setMetrics] = useState(null);

  useEffect(() => () => {
    if (imageUrl) URL.revokeObjectURL(imageUrl);
  }, [imageUrl]);

  const upload = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setImageUrl(url);
    setResultUrl('');
    setMetrics(null);
    setStatus('Mark the area to remove.');
  };

  useEffect(() => {
    if (!imageUrl) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.onload = () => {
      const maxWidth = 920;
      const scale = Math.min(1, maxWidth / img.naturalWidth);
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    };
    img.src = imageUrl;
  }, [imageUrl]);

  const paint = (event) => {
    if (!drawing || !imageUrl) return;
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const ctx = canvas.getContext('2d');
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const x = (event.clientX - rect.left) * scaleX;
    const y = (event.clientY - rect.top) * scaleY;
    const radius = (brushSize / 2) * Math.max(scaleX, scaleY);
    ctx.beginPath();
    ctx.fillStyle = 'rgba(239, 68, 68, 0.75)';
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  };

  const process = async () => {
    if (!imageUrl) return;
    setBusy(true);
    setStatus('Processing image...');
    try {
      const original = new Image();
      original.src = imageUrl;
      await original.decode();

      const sourceCanvas = document.createElement('canvas');
      sourceCanvas.width = original.naturalWidth;
      sourceCanvas.height = original.naturalHeight;
      const sourceCtx = sourceCanvas.getContext('2d');
      sourceCtx.drawImage(original, 0, 0);

      const displayCanvas = canvasRef.current;
      const maskCanvas = document.createElement('canvas');
      maskCanvas.width = sourceCanvas.width;
      maskCanvas.height = sourceCanvas.height;
      const maskCtx = maskCanvas.getContext('2d');
      const displayImage = displayCanvas.getContext('2d').getImageData(0, 0, displayCanvas.width, displayCanvas.height);
      for (let y = 0; y < displayCanvas.height; y += 1) {
        for (let x = 0; x < displayCanvas.width; x += 1) {
          const i = (y * displayCanvas.width + x) * 4;
          if (displayImage.data[i] > 150 && displayImage.data[i + 1] < 180 && displayImage.data[i + 2] < 180) {
            const sx = Math.min(sourceCanvas.width - 1, Math.floor(x * sourceCanvas.width / displayCanvas.width));
            const sy = Math.min(sourceCanvas.height - 1, Math.floor(y * sourceCanvas.height / displayCanvas.height));
            maskCtx.fillStyle = '#fff';
            maskCtx.fillRect(sx, sy, 1, 1);
          }
        }
      }

      const [imageBlob, maskBlob] = await Promise.all([
        new Promise((resolve) => sourceCanvas.toBlob(resolve, 'image/png')),
        new Promise((resolve) => maskCanvas.toBlob(resolve, 'image/png'))
      ]);
      const form = new FormData();
      form.append('image', imageBlob, 'image.png');
      form.append('mask', maskBlob, 'mask.png');
      form.append('method', method);

      const response = await fetch('/api/inpaint', { method: 'POST', body: form });
      if (!response.ok) throw new Error(await response.text());
      setResultUrl(URL.createObjectURL(await response.blob()));
      setMetrics({
        method: response.headers.get('X-Inpaint-Method'),
        processing: response.headers.get('X-Processing-Ms')
      });
      setStatus('Inpainting complete.');
    } catch (error) {
      setStatus(`Unable to process image: ${error.message}`);
    } finally {
      setBusy(false);
    }
  };

  const clearMask = () => {
    if (!imageUrl) return;
    setStatus('Mask cleared. Paint the area again.');
    const canvas = canvasRef.current;
    const img = new Image();
    img.onload = () => canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
    img.src = imageUrl;
  };

  return (
    <main>
      <header>
        <h1>Repix</h1>
        <p>Accessible image inpainting</p>
      </header>
      <section className="controls" aria-label="Image controls">
        <label className="button">
          Choose image
          <input type="file" accept="image/png,image/jpeg" onChange={upload} />
        </label>
        <label>Method
          <select value={method} onChange={(e) => setMethod(e.target.value)}>
            <option value="isotropic">Isotropic diffusion</option>
            <option value="anisotropic">Anisotropic diffusion</option>
            <option value="tv">TV inpainting</option>
          </select>
        </label>
        <label>Brush
          <input type="range" min="8" max="80" value={brushSize} onChange={(e) => setBrushSize(Number(e.target.value))} />
        </label>
        <button type="button" onClick={clearMask} disabled={!imageUrl}>Clear mask</button>
        <button type="button" className="primary" onClick={process} disabled={!imageUrl || busy}>
          {busy ? 'Processing...' : 'Remove area'}
        </button>
      </section>
      <p className="status" role="status" aria-live="polite">{status}</p>
      <section className="workspace">
        <article>
          <h2>Original / Mask</h2>
          {imageUrl
            ? <canvas ref={canvasRef} aria-label="Paint mask over image"
                onPointerDown={() => setDrawing(true)}
                onPointerUp={() => setDrawing(false)}
                onPointerLeave={() => setDrawing(false)}
                onPointerMove={paint} />
            : <div className="empty">No image loaded</div>}
        </article>
        <article>
          <h2>Result</h2>
          {resultUrl
            ? <img src={resultUrl} alt="Inpainted result" />
            : <div className="empty">Result appears here</div>}
        </article>
      </section>
      {metrics && <p className="metrics">{metrics.method} completed in {metrics.processing} ms</p>}
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
