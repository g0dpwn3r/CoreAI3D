#pragma once

#include "CoreAI3DCommon.hpp"

#include "Train.hpp"
#include "Core.hpp"
#include "Database.hpp"
#include <mutex>

class Training;
class CoreAI;

class Language
{
public:
    Language(std::string& embedingFile, int& embeddingDim, std::string& dbHost, int& dbPort,
        std::string& dbUser, std::string& dbPassword,
        std::string& dbSchema, int sslDummy, std::string& lang, int& inputSize, int& outputSize, int& layers, int& neurons, int sessionId = 1);
    std::string detectLanguage(const std::string& text);
    std::vector<float> encodeText(const std::string& text);
    void setCurrentLanguage(const std::string& languageCode);

    CoreAI* getCore();
    Training* getTrainer();

    bool getLastResponseUsedWebSearch() const { return lastResponseUsedWebSearch; }
    std::string getLastWebSearchQuery() const { return lastWebSearchQuery; }

    std::string currentLang = "en";

    static std::vector<float> flattenEmbeddings(const std::unordered_map<std::string, std::vector<float>>& embeddingsByLang);

    static int detectMaxSeqLength(const std::string& filename);

    float cosine_similarity(std::vector<float> a, std::vector<float> b);
    std::vector<float> generateRandomEmbedding();
    std::unordered_map<std::string, std::vector<float>> loadWordEmbeddingsFromFile(const std::string& filepath, int expectedDim);
    int chat();
    std::string respond(const std::string& message);
    std::string respond(const std::string& message, const nlohmann::json& files);
    std::string callOllama(const std::string& prompt, const std::string& context = "");
    std::string callFreeLLMApi(const std::string& prompt, const std::string& context = "");
    std::string callFreeLLMApi(const std::string& prompt, const std::string& context, const nlohmann::json& files);

    // --- Code generation intelligence (Phase 2/6) ---
    // Returns a structured JSON string with type/language/filename/code so the
    // frontend can open a Code Canvas with the full, properly formatted source.
    std::string generateCode(const std::string& request);
    // Detects whether the user message is asking for a source file.
    bool isCodeGenerationRequest(const std::string& message);
    // Extracts the requested language from a code-generation request.
    std::string detectRequestedLanguage(const std::string& message);
    void setLlmConfig(const std::string& provider, const std::string& baseUrl, const std::string& model, double temperature, int maxTokens, const std::string& apiKey = "");
    void learnFromExchange(const std::string& userInput, const std::string& aiResponse);
    
    // Creator Identity (Phase 1)
    std::string getCreatorIdentityContext() const;
    std::string getCreatorIdentityAnswer() const;
    void loadCreatorIdentityFromConfig();
    
    // Memory retrieval (Phase 2)
    std::vector<std::pair<std::string, std::string>> getRelevantMemories(const std::string& userId, const std::string& query) const;
    std::string buildMemoryContext(const std::string& userId, const std::string& query) const;
    
    // Memory extraction from conversation (Phase 2)
    void extractAndSaveMemories(const std::string& userInput, const std::string& aiResponse);
    
    // Knowledge base retrieval (Phase 4)
    std::vector<std::pair<std::string, std::string>> getRelevantKnowledge(const std::string& query) const;
    std::string buildKnowledgeContext(const std::string& query) const;
    
    // Project intelligence (Phase 7)
    std::vector<std::pair<std::string, std::string>> getRelevantProjectFiles(const std::string& query) const;
    std::string buildProjectContext(const std::string& query) const;
    
    // Advanced reasoning (Phase 3)
    struct ReasoningContext {
        std::string intent;
        std::vector<std::string> context_keys;
        std::vector<std::string> decomposition;
        std::string memory_context;
        std::string knowledge_context;
        std::string project_context;
        std::string creator_context;
    };
    ReasoningContext buildReasoningContext(const std::string& userId, const std::string& message) const;
    std::string constructEnhancedPrompt(const std::string& message, const ReasoningContext& ctx) const;
    
    // Answer Quality (Phase 6)
    struct AnswerQualityResult {
        bool valid = true;
        std::string errorMessage;
        std::vector<std::string> warnings;
    };
    AnswerQualityResult validateAnswerQuality(const std::string& response) const;
    std::string formatCodeBlocks(const std::string& response) const;
    
    std::unordered_map<std::string, std::vector<float>> embeddingsByLang;

    std::unordered_map<std::string, std::vector<float>> createEmbeddingsByLang(int embeddingDim);
    std::vector<std::string> tokenize(const std::string& text);
private:


    int embeddingDim = 300;
    int inputSize;
    int outputSize;
    int layers;
    int neurons;
    int dbPort;
    int sessionId;
    std::string embedingFile;
    std::string dbHost;
    std::string dbUser;
    std::string dbPassword;
    std::string dbSchema;
    int sslDummy;
    bool createTables;
    std::unordered_map<std::string, std::vector<float>> db;

    std::vector<std::pair<std::string, std::string>> conversationMemory;
    std::unordered_map<std::string, std::string> knowledgeBase;
    bool embeddingsLoaded = false;
    std::mutex respondMutex;

    // Personality and emotional learning
    std::string userName = "";
    std::unordered_map<std::string, int> emotionFrequency;  // Track emotional themes user brings up
    std::unordered_map<std::string, int> topicPreferences;  // Track topics user cares about
    int conversationCount = 0;
    float happinessScore = 0.5f;  // Rolling average of user's emotional state (0.0 = sad, 1.0 = happy)
    int humorLevel = 0;  // 0 = neutral, scales with user's humor usage

    // Web search
    bool lastResponseUsedWebSearch = false;
    std::string lastWebSearchQuery = "";
    std::string llmProvider = "ollama";
    std::string llmBaseUrl = "http://localhost:11434";
    std::string llmModel = "qwen2.5:7b-instruct";
    double llmTemperature = 0.7;
    int llmMaxTokens = 512;
    std::string llmApiKey;
    
    // PHASE 5: Enhanced multi-source web search
    struct SearchResult {
        std::string title;
        std::string snippet;
        std::string url;
        std::string source;
        float relevance = 0.0f;
    };
    std::vector<SearchResult> searchMultipleSources(const std::string& query);
    std::string webSearch(const std::string& query);
    std::string summarizeWebResult(const std::string& query, const std::string& rawResult);
    bool shouldSearchWeb(const std::string& message);

    std::unique_ptr<CoreAI> core;
    std::unique_ptr<Training> trainer;
    std::unique_ptr<class Database> database;
    std::string answer(std::vector<float>& textEmbedding);
    std::vector<float> findClosestWord(const std::string& word);

    // New methods for learning from conversations
    std::vector<std::pair<std::string, std::string>> parseConversation(const std::string& conversation);
    std::unordered_map<std::string, std::vector<float>> extractContext(const std::vector<std::pair<std::string, std::string>>& parsedConversation);
    void learnFromConversation(const std::string& conversation);

    // ===================================================================
    // PHASE 8: Multi-modal Learning via Chat
    // ===================================================================
    
    // Feature extraction methods for various media types
    std::vector<float> extractVideoFeatures(const std::string& videoPath);
    std::vector<float> extractAudioFeatures(const std::string& audioPath);
    std::vector<float> extract3DModelFeatures(const std::string& modelPath);
    std::vector<float> extractMusicFeatures(const std::string& musicPath);
    std::vector<float> extractImageFeaturesFromFile(const std::string& imagePath);
    std::vector<float> extractTextFeaturesFromFile(const std::string& filePath);
    
    // Learning methods - store extracted features for future recall
    bool learnFromVideo(const std::string& videoPath, const std::string& description);
    bool learnFromAudio(const std::string& audioPath, const std::string& description);
    bool learnFrom3DModel(const std::string& modelPath, const std::string& description);
    bool learnFromMusic(const std::string& musicPath, const std::string& description);
    bool learnFromImageFile(const std::string& imagePath, const std::string& description);
    bool learnFromTextFile(const std::string& filePath, const std::string& description);
    
    // Helper: determine file type from extension
    std::string getFileTypeFromExtension(const std::string& filename);
    bool isVideoFile(const std::string& filename);
    bool isAudioFile(const std::string& filename);
    bool isMusicFile(const std::string& filename);
    bool is3DModelFile(const std::string& filename);
    bool isImageFile(const std::string& filename);
    bool isTextFile(const std::string& filename);


};
