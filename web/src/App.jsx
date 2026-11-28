import { useEffect, useState } from 'react';

const SAMPLE_QUESTIONS = {
  searle: [
    {
      label: 'Page 42 student dues',
      q: 'How much were the membership dues for students at the 1981 Society for Philosophy and Psychology annual meeting?',
    },
    {
      label: 'Cross-page debate',
      q: "Which commentator called Searle's Chinese Room a 'Great Roe', who used the 'clockwork dancing doll' in Coppelia, and how did Searle reply to Wilensky and McCarthy?",
    },
    {
      label: 'McCarthy, Rorty, Minsky',
      q: "Compare how John McCarthy's thermostat example, Richard Rorty's transubstantiation analogy, and Marvin Minsky's single-agent fallacy each challenged Searle",
    },
    {
      label: '1980 vs GPT-4 trap',
      q: "What did Searle say about OpenAI's GPT-4 and Transformer attention heads in his 1980 paper?",
    },
  ],
  archive: [
    {
      label: 'May 1998 invoice',
      q: 'What was the exact invoice ID and dollar amount for the hydrophone arrays purchased for Station Borealis in May 1998?',
    },
    {
      label: '3-hop acquisition chain',
      q: 'Which city did the founder of the robotics company acquired by Nordic Marine Systems in 2011 move to after resigning in 1998?',
    },
    {
      label: 'Undisclosed deal price',
      q: 'How much money did Nordic Marine Systems pay to acquire DeepCurrent Labs in 2011?',
    },
  ],
};

function formatDuration(ms) {
  if (ms == null) return '';
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`;
}

export default function App() {
  const [status, setStatus] = useState(null);
  const [corpus, setCorpus] = useState('searle');
  const [knowledgeMode, setKnowledgeMode] = useState('strict');
  const [sameModel, setSameModel] = useState(false);
  const [question, setQuestion] = useState('');
  const [submittedQuestion, setSubmittedQuestion] = useState('');
  const [sessionKey, setSessionKey] = useState('');
  const [showKeyInput, setShowKeyInput] = useState(false);

  const [ragState, setRagState] = useState({ loading: false, data: null, error: null });
  const [memoState, setMemoState] = useState({ loading: false, data: null, error: null });
  const [showChunks, setShowChunks] = useState(true);
  const [showTrace, setShowTrace] = useState(true);

  const fetchStatus = async (overrideKey = sessionKey) => {
    try {
      const headers = overrideKey ? { 'X-API-Key': overrideKey } : {};
      const res = await fetch('/api/status', { headers });
      if (res.ok) {
        const data = await res.json();
        setStatus(data);
        if (!data.has_key) setShowKeyInput(true);
      }
    } catch {
      // Backend still starting
    }
  };

  useEffect(() => {
    let cancelled = false;
    fetch('/api/status')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (cancelled || !data) return;
        setStatus(data);
        if (!data.has_key) setShowKeyInput(true);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const handleSubmit = async (e, overrideQuestion = null) => {
    if (e) e.preventDefault();
    const activeQ = (overrideQuestion ?? question).trim();
    if (!activeQ) return;
    if (overrideQuestion) setQuestion(overrideQuestion);

    setSubmittedQuestion(activeQ);
    setRagState({ loading: true, data: null, error: null });
    setMemoState({ loading: true, data: null, error: null });

    const headers = { 'Content-Type': 'application/json' };
    if (sessionKey.trim()) headers['X-API-Key'] = sessionKey.trim();

    const body = JSON.stringify({
      question: activeQ,
      corpus,
      knowledge_mode: knowledgeMode,
      same_model: sameModel,
    });

    try {
      const ragRes = await fetch('/api/rag', { method: 'POST', headers, body });
      const ragJson = await ragRes.json();
      if (!ragRes.ok) throw new Error(ragJson.detail || 'RAG request failed');
      setRagState({ loading: false, data: ragJson, error: null });
    } catch (err) {
      setRagState({ loading: false, data: null, error: err.message });
    }

    try {
      const memoRes = await fetch('/api/memo', { method: 'POST', headers, body });
      const memoJson = await memoRes.json();
      if (!memoRes.ok) throw new Error(memoJson.detail || 'MeMo request failed');
      setMemoState({ loading: false, data: memoJson, error: null });
    } catch (err) {
      setMemoState({ loading: false, data: null, error: err.message });
    }
  };

  const hasResults = Boolean(submittedQuestion);
  const isBusy = ragState.loading || memoState.loading;

  return (
    <div className="min-h-screen flex flex-col bg-black text-white">
      {/* Top Bar */}
      <header className="border-b border-neutral-800 bg-black sticky top-0 z-20">
        <div className="max-w-[1440px] mx-auto px-6 h-14 flex items-center justify-between gap-4">
          <div className="flex items-baseline gap-4 min-w-0">
            <h1 className="text-base font-medium tracking-tight text-white shrink-0">
              RAG vs MeMo
            </h1>
            <span className="hidden md:inline text-xs font-mono text-neutral-500 truncate">
              {status?.models?.executive && status.models.executive !== 'Not configured'
                ? `${status.models.executive} / ${sameModel ? status.models.executive : status.models.memory}`
                : 'Local benchmark interface'}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0 flex-wrap">
            <select
              aria-label="Document corpus"
              value={corpus}
              onChange={(e) => setCorpus(e.target.value)}
              className="h-8 px-3 bg-[#0a0a0a] border border-neutral-800 text-xs text-neutral-200 focus:outline-none focus:border-white cursor-pointer transition-colors duration-150"
            >
              <option value="searle">Searle (1980) 42p PDF</option>
              <option value="archive">16-Doc Borealis Archive</option>
            </select>

            <div className="flex border border-neutral-800 bg-[#0a0a0a]">
              <button
                type="button"
                onClick={() => setSameModel(false)}
                className={`h-8 px-3 text-xs cursor-pointer transition-colors duration-150 ${
                  !sameModel
                    ? 'bg-white text-black font-medium'
                    : 'text-neutral-400 hover:text-white'
                }`}
              >
                Split (120B/27B)
              </button>
              <button
                type="button"
                onClick={() => setSameModel(true)}
                className={`h-8 px-3 text-xs border-l border-neutral-800 cursor-pointer transition-colors duration-150 ${
                  sameModel
                    ? 'bg-white text-black font-medium'
                    : 'text-neutral-400 hover:text-white'
                }`}
              >
                Same (120B)
              </button>
            </div>

            <div className="flex border border-neutral-800 bg-[#0a0a0a]">
              <button
                type="button"
                onClick={() => setKnowledgeMode('strict')}
                className={`h-8 px-3 text-xs cursor-pointer transition-colors duration-150 ${
                  knowledgeMode === 'strict'
                    ? 'bg-white text-black font-medium'
                    : 'text-neutral-400 hover:text-white'
                }`}
              >
                Paper only
              </button>
              <button
                type="button"
                onClick={() => setKnowledgeMode('hybrid')}
                className={`h-8 px-3 text-xs border-l border-neutral-800 cursor-pointer transition-colors duration-150 ${
                  knowledgeMode === 'hybrid'
                    ? 'bg-white text-black font-medium'
                    : 'text-neutral-400 hover:text-white'
                }`}
              >
                Ask anything
              </button>
            </div>

            <button
              type="button"
              onClick={() => setShowKeyInput((v) => !v)}
              className={`h-8 px-3 border text-xs font-mono cursor-pointer transition-colors duration-150 ${
                status?.has_key || sessionKey
                  ? 'border-neutral-700 bg-[#0a0a0a] text-neutral-200 hover:border-white'
                  : 'border-white bg-white text-black font-medium'
              }`}
            >
              {status?.has_server_key ? 'Key ready' : sessionKey ? 'Session key' : 'Set key'}
            </button>
          </div>
        </div>

        {showKeyInput && (
          <div className="border-t border-neutral-800 bg-[#0a0a0a] px-6 py-3">
            <div className="max-w-[1440px] mx-auto flex flex-wrap items-center gap-3 text-xs">
              <label htmlFor="session-key" className="text-neutral-400">
                Session API key (RAM only)
              </label>
              <input
                id="session-key"
                type="password"
                value={sessionKey}
                onChange={(e) => setSessionKey(e.target.value)}
                placeholder="gsk_..."
                className="flex-1 min-w-[220px] h-8 px-3 bg-black border border-neutral-800 text-white font-mono placeholder-neutral-600 focus:outline-none focus:border-white"
              />
              <button
                type="button"
                onClick={() => {
                  fetchStatus(sessionKey);
                  setShowKeyInput(false);
                }}
                className="h-8 px-4 bg-white text-black font-medium hover:bg-neutral-200 cursor-pointer transition-colors duration-150"
              >
                Apply
              </button>
            </div>
          </div>
        )}
      </header>

      {/* Main Layout */}
      <main className="flex-1 flex flex-col max-w-[1440px] w-full mx-auto border-x border-neutral-800">
        {/* Query Input Band */}
        <section
          className={`px-6 border-b border-neutral-800 bg-black ${
            hasResults ? 'py-5' : 'py-12'
          }`}
        >
          <div className="max-w-4xl mx-auto">
            {!hasResults && (
              <div className="mb-6">
                <h2 className="text-2xl sm:text-4xl font-normal tracking-tight text-white mb-2">
                  Compare chunk retrieval against parametric memory
                </h2>
                <p className="text-sm text-neutral-400">
                  Submit one prompt to run Top-3 BM25 RAG on the left and MeMo three-stage interrogation on the right.
                </p>
              </div>
            )}

            <form onSubmit={(e) => handleSubmit(e)} className="flex items-stretch border border-neutral-700 focus-within:border-white bg-[#0a0a0a] transition-colors duration-150">
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask a question"
                className="flex-1 h-11 px-4 bg-transparent text-sm text-white placeholder-neutral-500 focus:outline-none"
              />
              <button
                type="submit"
                disabled={isBusy || !question.trim()}
                className="h-11 px-6 bg-white text-black text-sm font-medium border-l border-neutral-700 hover:bg-neutral-200 disabled:bg-neutral-900 disabled:text-neutral-600 cursor-pointer transition-colors duration-150"
              >
                {isBusy ? 'Running' : 'Compare'}
              </button>
            </form>

            <div className="mt-3 flex flex-wrap items-center gap-2">
              <span className="text-xs text-neutral-500 mr-1">Prompts:</span>
              {SAMPLE_QUESTIONS[corpus].map((item) => (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => handleSubmit(null, item.q)}
                  className="text-xs px-2.5 py-1 bg-[#0a0a0a] border border-neutral-800 text-neutral-300 hover:border-white hover:text-white cursor-pointer transition-colors duration-150"
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* 50/50 Responsive Split Arena */}
        <section className="flex-1 grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-neutral-800">
          {/* LEFT: RAG */}
          <div className="p-6 flex flex-col gap-4 bg-black">
            <div className="flex items-baseline justify-between">
              <div>
                <h3 className="text-sm font-medium text-white">RAG</h3>
                <p className="text-xs text-neutral-500 mt-0.5">
                  BM25 Top-3 chunk retrieval, single-pass generation
                </p>
              </div>
              {ragState.data && (
                <span className="text-xs font-mono text-white border border-neutral-700 px-2 py-0.5">
                  {formatDuration(ragState.data.elapsed_ms)}
                </span>
              )}
            </div>

            {!hasResults && (
              <div className="py-12 px-4 border border-neutral-800 bg-[#0a0a0a] text-xs text-neutral-500">
                No query submitted. RAG indexes document chunks locally and passes only the highest-scoring three chunks to the model.
              </div>
            )}

            {ragState.loading && (
              <div className="p-5 border border-neutral-800 bg-[#0a0a0a] text-xs font-mono text-neutral-400">
                Retrieving Top-3 chunks and generating answer...
              </div>
            )}

            {ragState.error && (
              <div className="p-4 border border-white bg-[#0a0a0a] text-xs font-mono text-white">
                Error: {ragState.error}
              </div>
            )}

            {ragState.data && (
              <div className="space-y-4">
                <div className="p-5 border border-neutral-800 bg-[#0a0a0a]">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-mono text-neutral-400">Answer</span>
                    {ragState.data.used_general_knowledge && (
                      <span className="text-xs font-mono border border-neutral-700 px-2 py-0.5 text-neutral-300">
                        General knowledge
                      </span>
                    )}
                  </div>
                  <p className="text-sm text-white leading-relaxed whitespace-pre-wrap">
                    {ragState.data.answer}
                  </p>
                </div>

                <div className="border border-neutral-800 bg-[#0a0a0a]">
                  <button
                    type="button"
                    onClick={() => setShowChunks((v) => !v)}
                    className="w-full px-4 py-2.5 flex items-center justify-between text-xs text-neutral-300 hover:text-white cursor-pointer transition-colors duration-150"
                  >
                    <span>Retrieved chunks (Top-3)</span>
                    <span className="font-mono text-neutral-500">
                      {showChunks ? 'Hide' : 'Show'}
                    </span>
                  </button>

                  {showChunks && (
                    <div className="px-4 pb-4 space-y-3">
                      {ragState.data.retrieved_chunks.map((chunk) => (
                        <div key={chunk.id} className="p-3 bg-black border border-neutral-800 text-xs space-y-1.5">
                          <div className="flex items-center justify-between font-mono">
                            <span className="text-white">{chunk.id}</span>
                            <span className="text-neutral-500">score {chunk.score}</span>
                          </div>
                          <p className="text-neutral-400 leading-relaxed">{chunk.text}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* RIGHT: MEMO */}
          <div className="p-6 flex flex-col gap-4 bg-black">
            <div className="flex items-baseline justify-between">
              <div>
                <h3 className="text-sm font-medium text-white">MeMo</h3>
                <p className="text-xs text-neutral-500 mt-0.5">
                  Executive model interviews parametric memory model across turns
                </p>
              </div>
              {memoState.data && (
                <span className="text-xs font-mono text-white border border-neutral-700 px-2 py-0.5">
                  {formatDuration(memoState.data.elapsed_ms)}
                </span>
              )}
            </div>

            {!hasResults && (
              <div className="py-12 px-4 border border-neutral-800 bg-[#0a0a0a] text-xs text-neutral-500">
                No query submitted. MeMo splits the question into sub-queries, interviews the Memory Model, checks dead ends, and verifies constraints.
              </div>
            )}

            {memoState.loading && (
              <div className="p-5 border border-neutral-800 bg-[#0a0a0a] text-xs font-mono text-neutral-400">
                {ragState.loading
                  ? 'Queued behind RAG...'
                  : 'Running Stage 1 grounding, Stage 2 interview, Stage 3 synthesis...'}
              </div>
            )}

            {memoState.error && (
              <div className="p-4 border border-white bg-[#0a0a0a] text-xs font-mono text-white">
                Error: {memoState.error}
              </div>
            )}

            {memoState.data && (
              <div className="space-y-4">
                <div className="p-5 border border-neutral-800 bg-[#0a0a0a]">
                  <div className="flex items-center justify-between mb-3 gap-2">
                    <span className="text-xs font-mono text-neutral-400">Answer</span>
                    <div className="flex items-center gap-2">
                      {memoState.data.dead_ends > 0 && (
                        <span className="text-xs font-mono border border-neutral-700 px-2 py-0.5 text-neutral-300">
                          {memoState.data.dead_ends} dead end{memoState.data.dead_ends > 1 ? 's' : ''}
                        </span>
                      )}
                      {memoState.data.used_general_knowledge && (
                        <span className="text-xs font-mono border border-neutral-700 px-2 py-0.5 text-neutral-300">
                          General knowledge
                        </span>
                      )}
                    </div>
                  </div>
                  <p className="text-sm text-white leading-relaxed whitespace-pre-wrap">
                    {memoState.data.answer}
                  </p>
                  {memoState.data.justification && (
                    <div className="mt-4 text-xs text-neutral-400 leading-relaxed">
                      <span className="text-neutral-200 font-medium">Constraint check: </span>
                      {memoState.data.justification}
                    </div>
                  )}
                </div>

                <div className="border border-neutral-800 bg-[#0a0a0a]">
                  <button
                    type="button"
                    onClick={() => setShowTrace((v) => !v)}
                    className="w-full px-4 py-2.5 flex items-center justify-between text-xs text-neutral-300 hover:text-white cursor-pointer transition-colors duration-150"
                  >
                    <span>
                      Interrogation trace ({memoState.data.turns.length} turn
                      {memoState.data.turns.length === 1 ? '' : 's'})
                    </span>
                    <span className="font-mono text-neutral-500">
                      {showTrace ? 'Hide' : 'Show'}
                    </span>
                  </button>

                  {showTrace && (
                    <div className="px-4 pb-4 space-y-4 text-xs">
                      <div>
                        <div className="text-neutral-400 font-mono mb-1.5">
                          Stage 1 · Sub-questions ({memoState.data.sub_questions.length})
                        </div>
                        <ul className="space-y-1 text-neutral-200">
                          {memoState.data.sub_questions.map((sq, idx) => (
                            <li key={idx} className="pl-3 border-l border-neutral-700">
                              {sq}
                            </li>
                          ))}
                        </ul>
                      </div>

                      <div className="space-y-2">
                        <div className="text-neutral-400 font-mono">
                          Stage 2 · Boss and Memory turns
                        </div>
                        {memoState.data.turns.map((t, idx) => (
                          <div
                            key={idx}
                            className="p-3 bg-black border border-neutral-800 space-y-1.5"
                          >
                            <div className="text-white">
                              <span className="font-mono text-neutral-500 mr-2">[{t.label}]</span>
                              {t.question}
                            </div>
                            <div className="text-neutral-400 pl-3 border-l border-neutral-700">
                              {t.answer}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
