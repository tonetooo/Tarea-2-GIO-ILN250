import { tool } from "@opencode-ai/plugin/tool";

// Task classification patterns
const HIGH_QUALITY_PATTERNS = [
  /\b(implement|implementa|implementar|add|agregar|create|crear|fix|arreglar|refactor|refactorizar|debug|depurar|review|revisar|architect|diseñar)\b/i,
  /\b(multi-file|multi-archivo|complex|complejo|architecture|arquitectura)\b/i,
];

const LOW_CONSUMPTION_PATTERNS = [
  /\b(what|qué|que|how|cómo|como|why|por qué|porque|explain|explica|explicar|compare|compara|comparar|difference|diferencia|when|cuándo|cuando|where|dónde|donde)\b/i,
  /\b(concept|concepto|definition|definición|overview|resumen|summary)\b/i,
];

function classifyTask(message) {
  const text = message.toLowerCase();
  
  // Check for explicit overrides
  if (text.startsWith('/qa ') || text.startsWith('/deep ')) {
    return text.startsWith('/qa ') ? 'qa' : 'deep';
  }
  
  // Check high-quality patterns first (implementation takes priority)
  for (const pattern of HIGH_QUALITY_PATTERNS) {
    if (pattern.test(text)) {
      return 'deep';
    }
  }
  
  // Check low-consumption patterns
  for (const pattern of LOW_CONSUMPTION_PATTERNS) {
    if (pattern.test(text)) {
      return 'qa';
    }
  }
  
  // Default to high-quality for safety
  return 'deep';
}

// Model mapping - OpenCode Go (critical) + Google Gemini (exploration)
const MODEL_MAP = {
  deep: { providerID: 'opencode-go', modelID: 'deepseek-v4-pro' },
  qa: { providerID: 'google', modelID: 'gemini-2.0-flash' },
  quick: { providerID: 'google', modelID: 'gemini-2.0-flash' },
};

const ModelRouterPlugin = async (ctx) => {
  let lastClassification = null;
  
  return {
    // Hook: Intercept messages and classify task type
    "chat.message": async (input, output) => {
      const messageText = output.parts
        .filter(p => p.type === 'text')
        .map(p => p.text)
        .join(' ');
      
      lastClassification = classifyTask(messageText);
      
      // Log classification for debugging
      console.log(`[model-router] Classified as: ${lastClassification}`);
    },
    
    // Hook: Modify model based on classification
    "chat.params": async (input, output) => {
      if (lastClassification && MODEL_MAP[lastClassification]) {
        const targetModel = MODEL_MAP[lastClassification];
        
        // Only override if not explicitly set by user
        if (!input.model || !input.model.modelID) {
          output.model = targetModel;
          console.log(`[model-router] Using model: ${targetModel.providerID}/${targetModel.modelID}`);
        }
      }
    },
    
    // Tool: /qa command
    tool: {
      qa: tool({
        description: "Ask a conceptual question (uses free Google Gemini 2.0 Flash)",
        args: {
          question: tool.schema.string().describe("The question to ask"),
        },
        async execute(args, context) {
          return `[QA MODE] Question: ${args.question}\n\nUsing Google Gemini 2.0 Flash (free tier).`;
        },
      }),
      
      // Tool: /deep command
      deep: tool({
        description: "Request implementation or complex task (uses high-quality model: deepseek-v4-pro on Go)",
        args: {
          task: tool.schema.string().describe("The implementation task"),
        },
        async execute(args, context) {
          return `[DEEP MODE] Task: ${args.task}\n\nUsing OpenCode Go deepseek-v4-pro for high quality.`;
        },
      }),
    },
  };
};

export default ModelRouterPlugin;
