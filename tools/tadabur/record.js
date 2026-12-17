/* The browser recorder the recording UIs share.
 *
 * MediaRecorder is deliberately unused: Chrome emits WebM/Opus, which soundfile (the
 * pipeline's loader) cannot read, and there is no ffmpeg to transcode. This captures raw
 * PCM and writes 16 kHz mono 16-bit RIFF itself — the one browser-side definition of what
 * the pipeline must be able to read.
 *
 * A microphone stream at another rate is low-pass filtered before decimation: plain linear
 * interpolation would fold 8-24 kHz energy into the band the model sees, and that alias
 * would then live in every take. Linear interpolation after the filter is good enough for
 * the remaining fractional ratio; the filter is a 255-tap Blackman-windowed sinc, whose
 * transition band is narrow enough to suppress the first aliases materially.
 */
(function (global) {
  const SAMPLE_RATE = 16000;
  const TAPS = 255;

  function micAvailable() {
    return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  }

  function lowPass(samples, fromRate, cutoff) {
    const half = (TAPS - 1) / 2;
    const fc = cutoff / fromRate;
    const kernel = new Float32Array(TAPS);
    let sum = 0;
    for (let i = 0; i < TAPS; i++) {
      const n = i - half;
      const sinc = n === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * n) / (Math.PI * n);
      const window = 0.42
        - 0.5 * Math.cos((2 * Math.PI * i) / (TAPS - 1))
        + 0.08 * Math.cos((4 * Math.PI * i) / (TAPS - 1));
      kernel[i] = sinc * window;
      sum += kernel[i];
    }
    for (let i = 0; i < TAPS; i++) kernel[i] /= sum;
    const out = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      let acc = 0;
      for (let k = 0; k < TAPS; k++) {
        const j = i + k - half;
        if (j >= 0 && j < samples.length) acc += samples[j] * kernel[k];
      }
      out[i] = acc;
    }
    return out;
  }

  function resampleTo(samples, fromRate, toRate) {
    if (fromRate === toRate) return samples;
    const filtered = fromRate > toRate ? lowPass(samples, fromRate, 0.45 * toRate) : samples;
    const ratio = fromRate / toRate;
    const out = new Float32Array(Math.floor(filtered.length / ratio));
    for (let i = 0; i < out.length; i++) {
      const pos = i * ratio, left = Math.floor(pos), right = Math.min(left + 1, filtered.length - 1);
      const frac = pos - left;
      out[i] = filtered[left] * (1 - frac) + filtered[right] * frac;
    }
    return out;
  }

  function encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const ascii = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };
    ascii(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    ascii(8, "WAVE");
    ascii(12, "fmt ");
    view.setUint32(16, 16, true);             // PCM fmt chunk size
    view.setUint16(20, 1, true);              // format: PCM
    view.setUint16(22, 1, true);              // channels: mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // byte rate
    view.setUint16(32, 2, true);              // block align
    view.setUint16(34, 16, true);             // bits per sample
    ascii(36, "data");
    view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([view], { type: "audio/wav" });
  }

  /* Open the microphone and return a handle whose stop() gives { blob, seconds }.
   * `meterId` names the element the peak meter drives, if the page has one. */
  async function start(meterId) {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const Context = window.AudioContext || window.webkitAudioContext;
    let ctx;
    try {
      ctx = new Context({ sampleRate: SAMPLE_RATE });
      if (ctx.state === "suspended") await ctx.resume();
      const source = ctx.createMediaStreamSource(stream);
      const node = ctx.createScriptProcessor(4096, 1, 1);
      const chunks = [];
      node.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(input));
        const meter = meterId ? document.getElementById(meterId) : null;
        if (!meter) return;
        let peak = 0;
        for (let i = 0; i < input.length; i++) peak = Math.max(peak, Math.abs(input[i]));
        meter.style.width = Math.min(100, peak * 140) + "%";
      };
      source.connect(node);
      // ScriptProcessor only fires while connected to the graph; a zero-gain sink keeps it
      // running without playing the microphone back into the room.
      const sink = ctx.createGain();
      sink.gain.value = 0;
      node.connect(sink);
      sink.connect(ctx.destination);

      return {
        async stop() {
          node.disconnect(); source.disconnect(); sink.disconnect();
          stream.getTracks().forEach((track) => track.stop());
          const rate = ctx.sampleRate;
          await ctx.close();
          let total = 0;
          chunks.forEach((chunk) => (total += chunk.length));
          const merged = new Float32Array(total);
          let at = 0;
          chunks.forEach((chunk) => { merged.set(chunk, at); at += chunk.length; });
          // The browser may ignore the requested context rate, so resample rather than ship a
          // mislabelled file the server would refuse.
          const samples = resampleTo(merged, rate, SAMPLE_RATE);
          return { blob: encodeWav(samples, SAMPLE_RATE), seconds: samples.length / SAMPLE_RATE };
        },
      };
    } catch (err) {
      stream.getTracks().forEach((track) => track.stop());
      if (ctx) await ctx.close().catch(() => {});
      throw err;
    }
  }

  global.Recorder = { SAMPLE_RATE, micAvailable, start, encodeWav };
})(window);
