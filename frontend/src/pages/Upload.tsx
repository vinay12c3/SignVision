import { useEffect, useRef, useState } from "react";
import { Save, Sparkles, UploadCloud, Volume2 } from "lucide-react";
import { Badge, Button, ConfidenceRow, Notice, PageHeader, Panel, Segmented, useToast } from "../components/ui";
import { api, type Guess, type Hand, type RecMode, type VideoResult } from "../lib/api";
import { drawHands, speak } from "../lib/camera";

type ImageResult = { hands: Hand[]; top: Guess[]; model_ready: boolean };

function ImagePreview({ src, hands }: { src: string; hands: Hand[] }) {
  const img = useRef<HTMLImageElement | null>(null);
  const canvas = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const el = img.current;
    if (!el) return;
    const paint = () => drawHands(canvas.current, hands, el.clientWidth, el.clientHeight);
    if (el.complete) paint();
    el.addEventListener("load", paint);
    window.addEventListener("resize", paint);
    return () => {
      el.removeEventListener("load", paint);
      window.removeEventListener("resize", paint);
    };
  }, [src, hands]);
  return (
    <div className="relative mx-auto w-fit">
      <img ref={img} src={src} alt="Uploaded sign" className="block max-h-[26rem] max-w-full" />
      <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" />
    </div>
  );
}

const RANKS = ["1st", "2nd", "3rd"];

/** One of the top 3 guesses: rank, full name (long sentences wrap), bar and percentage. */
function RankRow({ rank, label, value }: { rank: number; label: string; value: number }) {
  const first = rank === 0;
  return (
    <li className={`rounded-lg px-3 py-2 ${first ? "bg-primary-soft ring-1 ring-primary/20" : "bg-subtle"}`}>
      <div className="flex items-baseline gap-2 text-[13px]">
        <span className={`w-8 shrink-0 font-semibold ${first ? "text-primary" : "text-fg-3"}`}>{RANKS[rank]}</span>
        <span className={`min-w-0 flex-1 break-words ${first ? "font-semibold text-fg" : "text-fg-2"}`}>{label}</span>
        <span className={`shrink-0 font-semibold ${first ? "text-primary" : "text-fg-2"}`}>{Math.round(value * 100)}%</span>
      </div>
      <span className="mt-1.5 ml-10 block h-1.5 overflow-hidden rounded-full bg-canvas">
        <span className={`block h-full rounded-full ${first ? "bar-fill" : "bg-border-strong"}`} style={{ width: `${Math.max(2, value * 100)}%` }} />
      </span>
    </li>
  );
}

export default function Upload() {
  const [mode, setMode] = useState<RecMode>("sentences");
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [imageRes, setImageRes] = useState<ImageResult | null>(null);
  const [videoRes, setVideoRes] = useState<VideoResult | null>(null);
  const [videoMode, setVideoMode] = useState<RecMode>("sentences");   // the mode videoRes was read in
  const runId = useRef(0);       // a newer file, mode or request makes older responses stale
  const [drag, setDrag] = useState(false);
  const toast = useToast();
  const isVideo = file?.type.startsWith("video/") ?? false;

  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);

  const choose = (f: File | undefined) => {
    if (!f) return;
    if (!f.type.startsWith("image/") && !f.type.startsWith("video/")) {
      setError("Choose a photo (JPG, PNG) or a video (MP4, WEBM, MOV).");
      return;
    }
    runId.current++;
    setError(null);
    setImageRes(null);
    setVideoRes(null);
    setFile(f);
    setUrl(URL.createObjectURL(f));
  };

  const run = async () => {
    if (!file) return;
    const id = ++runId.current;
    const runMode = mode;
    setBusy(true);
    setError(null);
    try {
      if (isVideo) {
        const r = await api.predictVideo(file, runMode);
        if (id !== runId.current) return;
        if (r.error) setError(r.error);
        setVideoRes(r);
        setVideoMode(runMode);
      } else {
        const r = await api.predictImage(file);
        if (id !== runId.current) return;
        setImageRes(r);
      }
    } catch (e) {
      if (id === runId.current) setError((e as Error).message);
    } finally {
      setBusy(false);      // a stale request still frees the button: only one runs on the server at a time
    }
  };

  const best = videoRes?.clip_top[0];
  // the model's "not a sign" class beats every real sign: the clip is probably a sign it was never trained on
  // (same rule as the server, which leaves the sentence text empty in that case)
  const unknown = !!videoRes && !!best && (videoRes.background ?? 0) >= best.confidence;
  // letters and words with signs found along the video: that sequence is the result, and the top 3 is for
  // the whole clip read as one sign. A sentence (or a clip with no sequence): the best of the top 3.
  const sequence = !!videoRes && videoMode !== "sentences" && !!videoRes.text;
  const resultText = videoRes ? (sequence ? videoRes.text : unknown ? "" : best?.display ?? "") : imageRes?.top[0]?.display ?? "";
  const save = async () => {
    try {
      await api.saveHistory(resultText, isVideo ? videoMode : "letters", isVideo ? "video" : "image");
      toast.show("Saved to history");
    } catch (e) {
      toast.show((e as Error).message, "error");
    }
  };

  return (
    <div>
      <PageHeader
        title="Photo or video"
        description="Translate a saved file. Photos are read as one letter or number; videos as a sentence, words or fingerspelling, with the top 3 guesses."
      />

      <div className="stagger grid gap-4 lg:grid-cols-[minmax(0,1fr)_360px]">
        <Panel title="File" icon={UploadCloud} accent="sky" actions={
            file && isVideo ? (
              <Segmented<RecMode>
                label="Video contains"
                value={mode}
                onChange={(m) => {
                  setMode(m);
                  runId.current++;                   // a request still running was for the old mode
                  setError(null);
                  setVideoRes(null);
                }}
                options={[
                  { value: "sentences", label: "Sentence" },
                  { value: "words", label: "Words" },
                  { value: "letters", label: "Letters" },
                ]}
              />
            ) : null
          }>
          {!url ? (
            <label
              onDragOver={(e) => {
                e.preventDefault();
                setDrag(true);
              }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDrag(false);
                choose(e.dataTransfer.files[0]);
              }}
              className={`flex cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-16 text-center transition-colors ${
                drag ? "border-primary bg-primary-soft" : "border-border-strong hover:bg-subtle"
              }`}
            >
              <span className="float grid h-12 w-12 place-items-center rounded-xl bg-primary-soft text-primary">
                <UploadCloud size={18} className="text-fg-2" aria-hidden />
              </span>
              <span>
                <span className="font-semibold text-primary">Click to upload</span>
                <span className="text-fg-2"> or drag and drop</span>
              </span>
              <span className="text-[12px] text-fg-3">JPG, PNG, MP4, WEBM or MOV</span>
              <input type="file" accept="image/*,video/*" className="sr-only" onChange={(e) => choose(e.target.files?.[0])} />
            </label>
          ) : (
            <div className="space-y-4">
              <div className="overflow-hidden rounded-lg bg-stage">
                {isVideo ? <video src={url} controls className="max-h-[26rem] w-full" /> : <ImagePreview src={url} hands={imageRes?.hands ?? []} />}
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button variant="primary" onClick={run} disabled={busy}>
                  {busy ? "Translating…" : isVideo ? "Translate video" : "Translate photo"}
                </Button>
                <label className="inline-flex h-9 cursor-pointer items-center rounded-lg px-3.5 font-medium text-fg-2 hover:bg-subtle hover:text-fg">
                  Choose another file
                  <input type="file" accept="image/*,video/*" className="sr-only" onChange={(e) => choose(e.target.files?.[0])} />
                </label>
                <span className="ml-auto truncate text-[12px] text-fg-3">{file?.name}</span>
              </div>
            </div>
          )}
          {error && <div className="mt-4"><Notice tone="error">{error}</Notice></div>}
        </Panel>

        <Panel
          title="Result"
          icon={Sparkles}
          accent="violet"
          actions={
            resultText ? (
              <>
                <Button size="sm" onClick={() => speak(resultText)}>
                  <Volume2 size={15} aria-hidden /> Speak
                </Button>
                <Button size="sm" onClick={save}>
                  <Save size={15} aria-hidden /> Save
                </Button>
              </>
            ) : null
          }
        >
          {!imageRes && !videoRes && <p className="text-fg-3">Upload a file and press Translate to see the result.</p>}

          {imageRes &&
            (!imageRes.hands.length ? (
              <p className="text-fg-2">No hand was found. Use a well-lit photo where the whole hand is visible.</p>
            ) : !imageRes.model_ready ? (
              <p className="text-fg-2">Hands found, but the letters model isn't trained yet.</p>
            ) : (
              <div className="space-y-4">
                <p className="text-[56px] leading-none font-semibold">{imageRes.top[0]?.display}</p>
                <div>
                  <p className="mb-1 text-[12px] font-medium text-fg-3">Top predictions</p>
                  {imageRes.top.map((g, i) => (
                    <ConfidenceRow key={g.label} label={g.display} value={g.confidence} strong={i === 0} />
                  ))}
                </div>
              </div>
            ))}

          {videoRes && !videoRes.error && (
            <div className="space-y-4">
              {sequence ? (
                <div>
                  <p className="mb-1 text-[12px] font-medium text-fg-3">{videoMode === "letters" ? "Spelled out" : "Signs in order"}</p>
                  <p className="text-[26px] leading-snug font-semibold break-words">{videoRes.text}</p>
                </div>
              ) : videoRes.clip_top.length > 0 ? (
                <div>
                  <p className="mb-1 flex items-center justify-between gap-2 text-[12px] font-medium text-fg-3">
                    Best match
                    {best && !unknown && <Badge tone={videoRes.confident ? "success" : "warning"}>{videoRes.confident ? "Confident" : "Not sure"}</Badge>}
                  </p>
                  {unknown ? (
                    <>
                      <p className="text-[22px] leading-snug font-semibold text-fg-2">Not a sign the model knows</p>
                      <p className="mt-1 text-[12px] text-fg-3">
                        {Math.round((videoRes.background ?? 0) * 100)}% "not a sign". It may be a sign that isn't in the
                        training data yet: add it on Record and train. The closest known signs are below.
                      </p>
                    </>
                  ) : (
                    <>
                      <p className="text-[26px] leading-snug font-semibold break-words">{best?.display}</p>
                      <p className="text-[13px] text-fg-2">{Math.round((best?.confidence ?? 0) * 100)}% match</p>
                      {!videoRes.confident && (
                        <p className="mt-1 text-[12px] text-fg-3">Low confidence: check the other two guesses below.</p>
                      )}
                    </>
                  )}
                </div>
              ) : (
                <p className="text-[24px] leading-snug font-semibold text-fg-3">No confident signs found</p>
              )}
              {videoRes.clip_top.length > 0 && (
                <div className="border-t border-border pt-3">
                  <p className="mb-2 text-[12px] font-medium text-fg-3">{sequence ? "Top 3 for the whole clip as one sign" : "Top 3"}</p>
                  <ol className="space-y-2" aria-label="Top 3 guesses">
                    {videoRes.clip_top.slice(0, 3).map((g, i) => (
                      <RankRow key={g.label} rank={i} label={g.display} value={g.confidence} />
                    ))}
                  </ol>
                </div>
              )}
              {videoMode !== "sentences" && videoRes.timeline.length > 0 && (
                <table className="w-full text-[13px]">
                  <thead>
                    <tr className="text-left text-[12px] text-fg-3">
                      <th className="pb-1 font-medium">Sign</th>
                      <th className="pb-1 text-right font-medium">Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {videoRes.timeline.map((t, i) => (
                      <tr key={i}>
                        <td className="py-1.5 font-medium">{t.display}</td>
                        <td className="py-1.5 text-right text-fg-2">
                          {t.start.toFixed(1)}–{t.end.toFixed(1)} s
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              <p className="text-[12px] text-fg-3">
                {videoRes.duration} s analysed, hands visible in{" "}
                {Math.round((videoRes.hand_frames / Math.max(1, videoRes.frames)) * 100)}% of frames
              </p>
            </div>
          )}
        </Panel>
      </div>
      {toast.node}
    </div>
  );
}
