import 'dotenv/config';
import express from 'express';
import type { Request, Response } from 'express';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, Type } from '@google/genai';
import mammoth from 'mammoth';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const MODEL_NAME = 'gemini-4-hydrogen';
const TRANSCRIBE_MODEL = 'gemini-3.5-transcribe';
const TTS_MODEL = 'gemini-3.8-flash-lite-tts';

function getAiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function getTtsClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    apiVersion: 'v1beta',
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function handleGeminiError(res: Response, err: unknown, fallbackMessage: string) {
  console.error('[BriefReady AI Error]', err);
  const message = err instanceof Error ? err.message : String(err);
  if (message.includes('API_KEY_INVALID') || message.includes('PERMISSION_DENIED') || message.includes('403')) {
    return res.status(403).json({
      error: 'Gemini API authentication failed. Please verify GEMINI_API_KEY in Settings > Secrets.',
      code: 'API_KEY_INVALID',
    });
  }
  if (message.includes('RESOURCE_EXHAUSTED') || message.includes('429')) {
    return res.status(429).json({
      error: 'Gemini API rate limit or quota exceeded. Please try again shortly or check your billing quota.',
      code: 'RATE_LIMIT',
    });
  }
  return res.status(502).json({
    error: `${fallbackMessage}: ${message}`,
    code: 'UPSTREAM_AI_ERROR',
  });
}

const analysisResponseSchema = {
  type: Type.OBJECT,
  properties: {
    projectName: {
      type: Type.STRING,
      description: 'Concise 2-5 word project title derived strictly from the client request.',
    },
    clarityScore: {
      type: Type.INTEGER,
      description: 'Honest 0-100 clarity readiness score based on how much concrete, unambiguous scope, timeline, budget, and technical detail was provided.',
    },
    clarityStatus: {
      type: Type.STRING,
      description: 'Short status summary such as Needs attention, Moderate clarity, or Ready to build.',
    },
    confirmed: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          requirement: { type: Type.STRING },
          evidenceQuote: {
            type: Type.STRING,
            description: 'Exact verbatim quote from the client request proving this requirement.',
          },
          category: { type: Type.STRING },
        },
        required: ['id', 'requirement', 'evidenceQuote', 'category'],
      },
    },
    unclear: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          statement: { type: Type.STRING },
          evidenceQuote: {
            type: Type.STRING,
            description: 'Exact phrase or sentence from the client request that is ambiguous.',
          },
          reason: { type: Type.STRING },
          suggestedClarification: { type: Type.STRING },
        },
        required: ['id', 'statement', 'evidenceQuote', 'reason', 'suggestedClarification'],
      },
    },
    missing: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          detail: { type: Type.STRING },
          importance: { type: Type.STRING },
          reason: { type: Type.STRING },
          suggestedQuestion: { type: Type.STRING },
          options: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
          },
        },
        required: ['id', 'detail', 'importance', 'reason', 'suggestedQuestion'],
      },
    },
    vagueWords: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          word: {
            type: Type.STRING,
            description: 'The exact vague word or short phrase as it appears in the client text.',
          },
          originalSentence: { type: Type.STRING },
          reasonWhyVague: { type: Type.STRING },
          requiredInformation: { type: Type.STRING },
          suggestedQuestion: { type: Type.STRING },
        },
        required: ['id', 'word', 'originalSentence', 'reasonWhyVague', 'requiredInformation', 'suggestedQuestion'],
      },
    },
    questions: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          category: { type: Type.STRING },
          question: { type: Type.STRING },
          options: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
          },
        },
        required: ['id', 'category', 'question'],
      },
    },
    assumptionWarnings: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          assumption: { type: Type.STRING },
          warning: { type: Type.STRING },
          evidenceCheck: { type: Type.STRING },
        },
        required: ['id', 'assumption', 'warning', 'evidenceCheck'],
      },
    },
    brief: {
      type: Type.OBJECT,
      properties: {
        title: { type: Type.STRING },
        overview: { type: Type.STRING },
        objective: { type: Type.STRING },
        confirmedRequirements: { type: Type.ARRAY, items: { type: Type.STRING } },
        pendingClarifications: { type: Type.ARRAY, items: { type: Type.STRING } },
        functionalRequirements: { type: Type.ARRAY, items: { type: Type.STRING } },
        nonFunctionalRequirements: { type: Type.ARRAY, items: { type: Type.STRING } },
        technologyPreferences: { type: Type.STRING },
        projectDeliverables: { type: Type.ARRAY, items: { type: Type.STRING } },
        timeline: { type: Type.STRING },
        budget: { type: Type.STRING },
        assumptionsRequiringConfirmation: { type: Type.ARRAY, items: { type: Type.STRING } },
        checklist: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              id: { type: Type.STRING },
              label: { type: Type.STRING },
              completed: { type: Type.BOOLEAN },
            },
            required: ['id', 'label', 'completed'],
          },
        },
      },
      required: [
        'title',
        'overview',
        'objective',
        'confirmedRequirements',
        'pendingClarifications',
        'functionalRequirements',
        'nonFunctionalRequirements',
        'technologyPreferences',
        'projectDeliverables',
        'timeline',
        'budget',
        'assumptionsRequiringConfirmation',
        'checklist',
      ],
    },
  },
  required: [
    'projectName',
    'clarityScore',
    'clarityStatus',
    'confirmed',
    'unclear',
    'missing',
    'vagueWords',
    'questions',
    'assumptionWarnings',
    'brief',
  ],
};

const scopeChangeSchema = {
  type: Type.OBJECT,
  properties: {
    originalScopeSummary: { type: Type.STRING },
    newlyRequestedFeatures: { type: Type.ARRAY, items: { type: Type.STRING } },
    additionalWork: { type: Type.ARRAY, items: { type: Type.STRING } },
    potentialTimelineImpact: { type: Type.STRING },
    potentialCostImpact: { type: Type.STRING },
    riskAndAssumptions: { type: Type.ARRAY, items: { type: Type.STRING } },
    clientImpactSummary: { type: Type.STRING },
  },
  required: [
    'originalScopeSummary',
    'newlyRequestedFeatures',
    'additionalWork',
    'potentialTimelineImpact',
    'potentialCostImpact',
    'riskAndAssumptions',
    'clientImpactSummary',
  ],
};

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    const ai = getAiClient();
    res.json({ ok: true, aiConfigured: Boolean(ai) });
  });

  // Document Parsing Route (.txt, .md, .docx, .pdf)
  app.post('/api/parse-document', async (req: Request, res: Response) => {
    try {
      const { filename, mimeType, base64Data } = req.body as {
        filename?: string;
        mimeType?: string;
        base64Data?: string;
      };

      if (!filename || typeof filename !== 'string' || !base64Data || typeof base64Data !== 'string') {
        return res.status(400).json({ error: 'Invalid file payload.' });
      }

      const ext = path.extname(filename).toLowerCase();
      const allowedExts = ['.txt', '.md', '.csv', '.docx', '.pdf'];
      if (!allowedExts.includes(ext)) {
        return res.status(400).json({
          error: 'Unsupported file format. Please upload a PDF, DOCX, TXT, or MD file.',
        });
      }

      const buffer = Buffer.from(base64Data, 'base64');
      if (buffer.byteLength === 0 || buffer.byteLength > 10 * 1024 * 1024) {
        return res.status(400).json({
          error: 'File must be between 1 byte and 10 MB.',
        });
      }

      if (ext === '.txt' || ext === '.md' || ext === '.csv') {
        const text = buffer.toString('utf8').trim();
        return res.json({ text, filename, method: 'utf8' });
      }

      if (ext === '.docx') {
        const result = await mammoth.extractRawText({ buffer });
        const text = result.value.trim();
        if (!text) {
          return res.status(422).json({ error: 'No readable text found in this DOCX document.' });
        }
        return res.json({ text, filename, method: 'mammoth' });
      }

      if (ext === '.pdf' || mimeType === 'application/pdf') {
        const ai = getAiClient();
        if (!ai) {
          return res.status(503).json({
            error: 'GEMINI_API_KEY is not configured for server-side PDF extraction. Please paste text or upload TXT/DOCX, or configure GEMINI_API_KEY in Settings > Secrets.',
            code: 'MISSING_API_KEY',
          });
        }
        const response = await ai.models.generateContent({
          model: MODEL_NAME,
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: 'application/pdf',
                  data: base64Data,
                },
              },
              {
                text: 'Extract all client requirements and project text verbatim from this PDF document. Return plain text only without commentary or embellishment.',
              },
            ],
          },
        });
        const text = (response.text ?? '').trim();
        if (!text) {
          return res.status(422).json({ error: 'Could not extract readable text from the PDF.' });
        }
        return res.json({ text, filename, method: 'gemini-pdf' });
      }

      return res.status(400).json({ error: 'Unsupported document type.' });
    } catch (err) {
      return handleGeminiError(res, err, 'Failed to parse document');
    }
  });

  // Primary Requirement Analysis Route
  app.post('/api/analyze', async (req: Request, res: Response) => {
    try {
      const { rawRequest, language = 'English', inputMethod = 'type' } = req.body as {
        rawRequest?: string;
        language?: string;
        inputMethod?: 'type' | 'upload' | 'voice';
      };

      if (!rawRequest || typeof rawRequest !== 'string' || rawRequest.trim().length < 5) {
        return res.status(400).json({
          error: 'Please enter a client request (at least 5 characters) to analyse.',
        });
      }

      if (rawRequest.length > 15000) {
        return res.status(400).json({
          error: 'Client request exceeds maximum length of 15,000 characters.',
        });
      }

      const ai = getAiClient();
      if (!ai) {
        return res.status(503).json({
          error: 'GEMINI_API_KEY is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets to run live AI analysis.',
          code: 'MISSING_API_KEY',
        });
      }

      const systemInstruction = `You are BriefReady, a strict evidence-based requirement analyst.
Your mission is to turn vague client requests into clear, structured, zero-hallucination project briefs.

NON-NEGOTIABLE RULES:
1. NEVER invent, guess, or assume unstated requirements, budgets, deadlines, tech stacks, page counts, login/payment systems, or deliverables.
2. Evidence-based extraction ONLY:
   - "confirmed": ONLY facts explicitly stated by the client. Every item MUST include an exact verbatim substring "evidenceQuote" copied from the client's message.
   - "unclear": Statements that exist in the request but are ambiguous, subjective, or underspecified (e.g., "modern", "clean", "quickly", "simple", "user-friendly", "ASAP", "showcase"). Must include exact "evidenceQuote".
   - "missing": Important project details NOT mentioned at all (e.g. exact deadline, page count, budget range, content/assets provider, hosting, authentication/login, payment integration, target audience, technology preferences). Do NOT confuse unclear items with missing items.
3. "vagueWords": Detect every ambiguous word or short expression in the client text ("modern", "clean", "quickly", "ASAP", "simple", "professional", "user-friendly", "advanced", "cheap", "etc."). Explain why it is vague, what exact info is needed, and provide a suggested clarification question. Do NOT replace vague words with assumed meanings.
4. "assumptionWarnings" (Assumption Firewall): List 2-4 common developer assumptions that someone might falsely jump to from this request (e.g. assuming an online store needs Stripe payment or user accounts when not mentioned), warning why it is NOT confirmed.
5. "questions": Generate unique, non-duplicate, prioritized clarification questions covering the unclear and missing details. Categories MUST be one of: "Timeline & Budget", "Scope & Design", "Technical", "Content & Assets". Provide 2-3 simple A/B/C multiple-choice "options" when helpful (e.g. ["Within 7 days", "Within 2-3 weeks", "Next month"]).
6. "brief": Populate the structured Project Brief strictly from confirmed facts. For ANY field or detail not explicitly confirmed by the client (such as timeline, budget, technologyPreferences, design style, etc.), write the exact literal string "[TO BE CONFIRMED]". Include a 5-step actionable "checklist" with realistic starting completion booleans (usually false unless already explicitly confirmed).
7. "clarityScore": Calculate an honest 0-100 readiness percentage. A vague 1-2 sentence prompt without deadline, budget, pages, or tech stack should score low (e.g. 25-40%). A detailed specification with timeline, budget, deliverables, and features scores higher (70-95%).
8. Language: Generate all natural-language descriptions, reasons, questions, and brief content in ${language}, while keeping the literal marker "[TO BE CONFIRMED]" in square brackets.`;

      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: `Client Request (${inputMethod}):\n"""\n${rawRequest.trim()}\n"""`,
        config: {
          systemInstruction,
          responseMimeType: 'application/json',
          responseSchema: analysisResponseSchema,
        },
      });

      const rawJson = (response.text ?? '{}').trim();
      const parsed = JSON.parse(rawJson);

      const now = new Date().toISOString();
      const record = {
        id: `br_${Date.now()}`,
        projectName: parsed.projectName || 'Untitled Project',
        createdAt: now,
        updatedAt: now,
        language,
        inputMethod,
        rawRequest: rawRequest.trim(),
        clarityScore: Math.max(0, Math.min(100, Number(parsed.clarityScore) || 0)),
        clarityStatus: parsed.clarityStatus || 'Needs attention',
        isDemoMode: false,
        confirmed: Array.isArray(parsed.confirmed) ? parsed.confirmed : [],
        unclear: Array.isArray(parsed.unclear) ? parsed.unclear : [],
        missing: Array.isArray(parsed.missing) ? parsed.missing : [],
        vagueWords: Array.isArray(parsed.vagueWords) ? parsed.vagueWords : [],
        questions: Array.isArray(parsed.questions)
          ? parsed.questions.map((q: Record<string, unknown>, idx: number) => ({
              ...q,
              id: String(q.id || `q_${idx + 1}`),
              selected: true,
            }))
          : [],
        assumptionWarnings: Array.isArray(parsed.assumptionWarnings) ? parsed.assumptionWarnings : [],
        brief: {
          ...parsed.brief,
          approvalStatus: 'draft',
        },
        scopeChanges: [],
      };

      return res.json(record);
    } catch (err) {
      return handleGeminiError(res, err, 'Requirement analysis failed');
    }
  });

  // Resolve [TO BE CONFIRMED] items when client sends clarification answers
  app.post('/api/resolve-clarifications', async (req: Request, res: Response) => {
    try {
      const { analysis, clientReply, language = 'English' } = req.body as {
        analysis?: Record<string, unknown>;
        clientReply?: string;
        language?: string;
      };

      if (!analysis || !clientReply || typeof clientReply !== 'string' || clientReply.trim().length < 3) {
        return res.status(400).json({ error: 'Please provide the client reply text to update the brief.' });
      }

      const ai = getAiClient();
      if (!ai) {
        return res.status(503).json({
          error: 'GEMINI_API_KEY is not configured on the server.',
          code: 'MISSING_API_KEY',
        });
      }

      const combinedRequest = `${String(analysis.rawRequest || '')}\n\n--- Client Clarification Reply ---\n${clientReply.trim()}`;

      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: `Original Request + Client Clarification Reply:\n"""\n${combinedRequest}\n"""\n\nRe-evaluate the complete analysis now that the client has replied. Move answered items from Unclear/Missing into Confirmed with exact evidenceQuotes from the client reply, resolve matching [TO BE CONFIRMED] fields in the brief, keep unanswered fields as [TO BE CONFIRMED], and recalculate clarityScore honestly. Output language: ${language}.`,
        config: {
          systemInstruction:
            'You are BriefReady. Strictly merge verified client answers without hallucinating any unanswered details. Keep unanswered details as [TO BE CONFIRMED].',
          responseMimeType: 'application/json',
          responseSchema: analysisResponseSchema,
        },
      });

      const parsed = JSON.parse((response.text ?? '{}').trim());
      const now = new Date().toISOString();

      return res.json({
        ...analysis,
        projectName: parsed.projectName || analysis.projectName,
        updatedAt: now,
        rawRequest: combinedRequest,
        clarityScore: Math.max(0, Math.min(100, Number(parsed.clarityScore) || 0)),
        clarityStatus: parsed.clarityStatus || 'Updated',
        confirmed: parsed.confirmed ?? analysis.confirmed,
        unclear: parsed.unclear ?? analysis.unclear,
        missing: parsed.missing ?? analysis.missing,
        vagueWords: parsed.vagueWords ?? analysis.vagueWords,
        questions: Array.isArray(parsed.questions)
          ? parsed.questions.map((q: Record<string, unknown>, idx: number) => ({
              ...q,
              id: String(q.id || `q_${idx + 1}`),
              selected: true,
            }))
          : analysis.questions,
        assumptionWarnings: parsed.assumptionWarnings ?? analysis.assumptionWarnings,
        brief: {
          ...parsed.brief,
          approvalStatus: (analysis.brief as Record<string, unknown>)?.approvalStatus || 'draft',
        },
      });
    } catch (err) {
      return handleGeminiError(res, err, 'Failed to process client clarifications');
    }
  });

  // Scope Change Preview Route
  app.post('/api/scope-change', async (req: Request, res: Response) => {
    try {
      const { analysis, newRequirements, language = 'English' } = req.body as {
        analysis?: Record<string, unknown>;
        newRequirements?: string;
        language?: string;
      };

      if (!analysis || !newRequirements || typeof newRequirements !== 'string' || newRequirements.trim().length < 3) {
        return res.status(400).json({ error: 'Please describe the newly requested client requirements.' });
      }

      const ai = getAiClient();
      if (!ai) {
        return res.status(503).json({
          error: 'GEMINI_API_KEY is not configured on the server.',
          code: 'MISSING_API_KEY',
        });
      }

      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: `Original Project Brief:\n${JSON.stringify(analysis.brief, null, 2)}\n\nOriginal Confirmed Requirements:\n${JSON.stringify(analysis.confirmed, null, 2)}\n\nNew Client Addition Request:\n"""\n${newRequirements.trim()}\n"""`,
        config: {
          systemInstruction: `You are BriefReady's Scope Change Analyst. Compare the newly requested features against the original brief.
RULES:
1. Clearly distinguish ESTIMATED impacts from CONFIRMED baseline values.
2. NEVER invent exact dollar prices or exact completion dates if no confirmed rate/deadline exists in the brief—describe qualitative or relative effort/time/cost impact (e.g., "Estimated: Moderate-to-High additional engineering effort; exact cost requires quotation confirmation").
3. Identify all newly requested features, additional technical/design/testing work required, risks/assumptions, and a clear client-facing summary message in ${language}.`,
          responseMimeType: 'application/json',
          responseSchema: scopeChangeSchema,
        },
      });

      const parsed = JSON.parse((response.text ?? '{}').trim());
      return res.json({
        id: `sc_${Date.now()}`,
        createdAt: new Date().toISOString(),
        newRequirementText: newRequirements.trim(),
        ...parsed,
      });
    } catch (err) {
      return handleGeminiError(res, err, 'Scope change analysis failed');
    }
  });

  // Voice Note / Microphone Audio Transcription Route (gemini-3.5-transcribe)
  app.post('/api/transcribe', async (req: Request, res: Response) => {
    try {
      const { base64Audio, mimeType = 'audio/webm', language = 'English' } = req.body as {
        base64Audio?: string;
        mimeType?: string;
        language?: string;
      };

      if (!base64Audio || typeof base64Audio !== 'string') {
        return res.status(400).json({ error: 'Audio payload is required for transcription.' });
      }

      const buffer = Buffer.from(base64Audio, 'base64');
      if (buffer.byteLength === 0 || buffer.byteLength > 12 * 1024 * 1024) {
        return res.status(400).json({ error: 'Audio recording must be between 1 byte and 12 MB.' });
      }

      const ai = getAiClient();
      if (!ai) {
        return res.status(503).json({
          error: 'GEMINI_API_KEY is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets to transcribe audio.',
          code: 'MISSING_API_KEY',
        });
      }

      const cleanMime = mimeType.split(';')[0].trim() || 'audio/webm';
      const response = await ai.models.generateContent({
        model: TRANSCRIBE_MODEL,
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: cleanMime,
                data: base64Audio,
              },
            },
            {
              text: `Transcribe the spoken client project request accurately verbatim in ${language} (or the spoken language if mixed). Preserve all numbers, deadlines, requirements, and unclear terms exactly as spoken without adding filler or commentary. Return plain transcript text only.`,
            },
          ],
        },
      });

      const transcript = (response.text ?? '').trim();
      if (!transcript) {
        return res.status(422).json({ error: 'No speech could be detected in the audio recording.' });
      }

      return res.json({ transcript });
    } catch (err) {
      return handleGeminiError(res, err, 'Audio transcription failed');
    }
  });

  // AI Voice Read-Aloud Route (gemini-3.8-flash-lite-tts)
  app.post('/api/tts', async (req: Request, res: Response) => {
    try {
      const { text, language = 'English', voiceName = 'Kore', style } = req.body as {
        text?: string;
        language?: string;
        voiceName?: string;
        style?: string;
      };

      if (!text || typeof text !== 'string' || text.trim().length < 2) {
        return res.status(400).json({ error: 'Text is required for voice synthesis.' });
      }

      const ttsAi = getTtsClient();
      if (!ttsAi) {
        return res.status(503).json({
          error: 'GEMINI_API_KEY is not configured on the server.',
          code: 'MISSING_API_KEY',
        });
      }

      const allowedVoices = ['Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr'];
      const chosenVoice = allowedVoices.includes(voiceName) ? voiceName : 'Kore';
      const trimmedText = text.trim().slice(0, 3500);

      const response = await ttsAi.models.generateContent({
        model: TTS_MODEL,
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: trimmedText,
                speechMetadata: {
                  style:
                    style ||
                    `Clear, warm, natural product specialist speaking ${language} at a comfortable pace`,
                },
              },
            ],
          },
        ],
        config: {
          responseModalities: ['AUDIO'],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: chosenVoice },
            },
          },
        },
      });

      const base64Audio =
        response.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data)?.inlineData?.data;

      if (!base64Audio) {
        return res.status(502).json({ error: 'TTS model returned no audio output.' });
      }

      return res.json({
        audioBase64: base64Audio,
        mimeType: 'audio/wav',
      });
    } catch (err) {
      return handleGeminiError(res, err, 'Voice synthesis failed');
    }
  });

  // Vite dev middleware or static dist serving
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found. Run npm run build.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`BriefReady server running at http://localhost:${PORT}`);
  });
}

startServer();
