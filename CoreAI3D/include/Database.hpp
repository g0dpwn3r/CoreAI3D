#pragma once
#include "CoreAI3DCommon.hpp"

#include <memory>
#include "Core.hpp"
#include "Train.hpp"
#include "Language.hpp"

#ifdef USE_MYSQL
#include <mysqlx/xdevapi.h>
#endif

// Forward declarations for nlohmann::json if needed in header for method signatures
using json = nlohmann::json;

// Simple enum to replace mysqlx::SSLMode
enum class SSLMode {
    DISABLED,
    REQUIRED,
    VERIFY_CA,
    VERIFY_IDENTITY
};

class Database
{
public:
    // Constructor uses MySQL X DevAPI Session on port 33060 by default
    Database(const std::string& host, unsigned int port, const std::string& user,
             const std::string& password, const std::string& schemaName,
             SSLMode ssl, bool createTables = false, bool verbose = false);

    void createTables();

    void saveAIModelState(
        int& datasetId, const std::vector<std::vector<float> >& inputData,
        const std::vector<std::vector<float> >& outputData,
        const std::vector<std::vector<float> >& hiddenData, // Changed to 2D
        const std::vector<float>& hiddenOutputData,         // Remains 1D
        const std::vector<float>& hiddenErrorData,          // Remains 1D
        const std::vector<std::vector<float> >& weightsHiddenInput,
        const std::vector<std::vector<float> >& weightsOutputHidden);

    // Struct to hold AI model state
    struct AIModelState
    {
        std::vector<std::vector<float> > inputData;
        std::vector<std::vector<float> > outputData; // Targets
        std::vector<std::vector<float> > hiddenData; // Changed to 2D
        std::vector<float> hiddenOutputData;         // Remains 1D
        std::vector<float> hiddenErrorData;          // Remains 1D
        std::vector<std::vector<float> > weightsHiddenInput;
        std::vector<std::vector<float> > weightsOutputHidden;
        // Add timestamp or version for loading latest state
    };

    AIModelState loadLatestAIModelState(int& datasetId);

    // Struct to hold loaded dataset data and metadata
    struct DatasetData
    {
        std::string datasetName;
        long long numRows = 0; // Changed to long long to match DB schema
        int numFeatures = 0;
        int numLabels = 0;
        std::vector<std::vector<float> > inputs;
        std::vector<std::vector<float> > targets;
    };

    // New methods for dataset management
    int addDataset(const std::string& datasetName,
        const std::string& description, int numRows, int numFeatures,
        int numLabels);
    void addDatasetRecord(int& datasetId, int rowIndex,
        const std::vector<float>& featureValues,
        const std::vector<float>& labelValues);
    void addDatasetRecord(int& datasetId, int rowIndex,
        const std::vector<float>& featureValues,
        const std::vector<float>& labelValues,
        const std::string& filename); // New method with filename tracking
    DatasetData
        getDataset(int& datasetId); // New method to load dataset and its metadata
    void updateDatasetRecordLabels(
        int& datasetId, int rowIndex,
        const std::vector<float>& labelValues); // New method to update labels
    void clearDatasetRecords(
        long long datasetId); // Changed to long long to match DB schema
    void removeDatasetFileRecords(
        long long datasetId, const std::string& filename); // New method to remove records by filename
    void updateDatasetRowCount(long long datasetId, int newRowCount); // New method to update dataset row count
    bool getDatasetRecords(long long datasetId,
        std::vector<std::vector<float>>& loadedInputs,
        std::vector<std::vector<float>>& loadedTargets,
        long long& loadedNumSamples,
        int& loadedInputSize, int& loadedOutputSize);
    std::vector<std::string> getDatasetFiles(long long datasetId); // New method to get files in dataset

    // NEW: Struct to hold prediction results for a single sample
    struct PredictionResult
    {
        std::vector<float> inputFeatures;
        std::vector<float> actualTargets;
        std::vector<float> predictedTargets;
    };

    // NEW: Method to save prediction results to the database
    void savePredictionResults(int& datasetId, int sampleIndex,
        const std::vector<float>& inputFeatures,
        const std::vector<float>& actualTargets,
        const std::vector<float>& predictedTargets);

    // NEW: Methods for learning settings management
    void saveLearningSettings(int& datasetId, double learningRate, int batchSize, int epochs,
                             double momentum = 0.0, double weightDecay = 0.0, double dropoutRate = 0.0,
                             const std::string& optimizer = "adam", const std::string& lossFunction = "mse",
                             const std::string& activationFunction = "relu");
    struct LearningSettings {
        double learningRate;
        int batchSize;
        int epochs;
        double momentum;
        double weightDecay;
        double dropoutRate;
        std::string optimizer;
        std::string lossFunction;
        std::string activationFunction;
    };
    LearningSettings loadLearningSettings(int& datasetId);

    // API key management methods
    void saveAPIKey(const std::string& apiKey, const std::string& description = "", bool isActive = true);
    bool validateAPIKey(const std::string& apiKey);
    void deactivateAPIKey(const std::string& apiKey);
    std::vector<std::pair<std::string, std::string>> getAPIKeys();

    // Beta key management methods (CA3D- prefixed keys used for coreai3d.nl registration)
    struct BetaKeyInfo {
        std::string id;
        std::string key;          // maps to `beta_key` database column
        std::string description;
        std::string email;
        int max_uses;
        int uses;
        bool is_active;
        std::string used_at;
        std::string created_at;
    };
    void saveBetaKey(const std::string& key, const std::string& description = "",
                     const std::string& email = "", const std::string& expires_at = "",
                     int max_uses = 0);
    std::vector<BetaKeyInfo> getBetaKeys();
    bool validateBetaKey(const std::string& key);
    bool useBetaKey(const std::string& key, const std::string& userId);
    void deactivateBetaKey(const std::string& key);
    // Get detailed status of a beta key for diagnostic/error reporting
    // Returns: "valid", "key_not_found", "key_revoked", "key_already_used", "key_expired", "key_max_uses_exceeded", "key_invalid"
    std::string getBetaKeyStatus(const std::string& key);

    // Creator Identity management (Phase 1)
    struct CreatorIdentity {
        int id;
        std::string full_name;
        std::string role;
        std::string project;
        std::string website;
        std::string github;
        std::string description;
        std::string updated_by;
        std::string created_at;
        std::string updated_at;
    };
    void saveCreatorIdentity(const CreatorIdentity& identity);
    CreatorIdentity getCreatorIdentity();
    CreatorIdentity getCreatorIdentityOrDefault(const CreatorIdentity& defaults);

    // User memory management (Phase 2)
    struct UserMemory {
        long long id;
        std::string user_id;
        std::string category;
        std::string key_name;
        std::string content;
        nlohmann::json embedding;
        std::string metadata;
        long long source_conversation_id;
        float confidence;
        int verified;
        int is_active;
        std::string created_at;
        std::string updated_at;
    };
    long long saveUserMemory(const UserMemory& memory);
    std::vector<UserMemory> getUserMemories(const std::string& userId, const std::string& category = "", int limit = 100);
    std::vector<UserMemory> searchUserMemories(const std::string& userId, const std::string& query, int limit = 20);
    UserMemory getUserMemory(long long id, const std::string& userId);
    bool deactivateUserMemory(long long id, const std::string& userId);
    bool deleteUserMemory(long long id, const std::string& userId);
    int countUserMemories(const std::string& userId);

    // Knowledge base management (Phase 4)
    struct KnowledgeEntry {
        long long id;
        std::string topic;
        std::string content;
        std::string source_url;
        std::string source_type;
        int verified;
        int retrieval_count;
        std::string last_verified_at;
        nlohmann::json embedding;
        std::string metadata;
        std::string created_at;
        std::string updated_at;
    };
    long long saveKnowledgeEntry(const KnowledgeEntry& entry);
    std::vector<KnowledgeEntry> searchKnowledge(const std::string& query, int limit = 20);
    std::vector<KnowledgeEntry> getKnowledgeByTopic(const std::string& topic, int limit = 20);
    bool verifyKnowledge(long long id);
    void incrementKnowledgeRetrieval(long long id);

    // Answer feedback (Phase 8)
    struct AnswerFeedback {
        long long id;
        std::string user_id;
        long long conversation_id;
        long long message_id;
        std::string rating;
        std::string comment;
        std::string answer_snapshot;
        std::string created_at;
    };
    long long saveAnswerFeedback(const AnswerFeedback& feedback);
    std::vector<AnswerFeedback> getFeedbackForConversation(long long conversationId);

    // Project index (Phase 7)
    struct ProjectIndexEntry {
        long long id;
        std::string file_path;
        std::string file_type;
        std::string language;
        std::string summary;
        nlohmann::json symbols;
        nlohmann::json dependencies;
        std::string last_indexed;
        std::string content_hash;
    };
    void upsertProjectIndex(const ProjectIndexEntry& entry);
    std::vector<ProjectIndexEntry> searchProjectIndex(const std::string& query, int limit = 20);
    std::vector<ProjectIndexEntry> getProjectFiles(const std::string& language = "");

    // Chat history management methods
    void ensureChatSessionExists(int sessionId, const std::string& sessionName = "");
    void saveChatMessage(int sessionId, const std::string& speaker, const std::string& message);
    void saveChatMessage(int sessionId, const std::string& role,
                          const std::string& content, const std::string& messageType,
                          float confidence = 1.0, const std::string& metadata = "");
    struct ChatMessage {
        int id;
        int sessionId;
        std::string role;
        std::string content;
        std::string messageType;
        float confidence;
        std::string timestamp;
        std::string metadata;
    };
    std::vector<ChatMessage> getChatMessages(int sessionId, int limit = 50);
    bool clearChatMessages(int sessionId);
    int saveChatSession(const std::string& sessionName, const std::string& userId,
                        const std::string& modelVersion, const std::string& status);
    std::vector<std::pair<std::string, std::string>> loadChatHistory(int sessionId);
    void saveModelState(int sessionId, const nlohmann::json& modelState);
    nlohmann::json loadLatestModelState(int sessionId);

    // Destructor for proper cleanup
    ~Database();

private:
    std::string dbHost;
    unsigned int dbPort;
    std::string dbUser;
    std::string dbPassword;
    std::string dbSchema;
    SSLMode sslMode;
    bool verbose;

#ifdef USE_MYSQL
    std::unique_ptr<mysqlx::Session> session;
#endif

    // Helper functions for BLOB conversion of 2D matrices
    std::vector<char> matrixToBlob(const std::vector<std::vector<float> >& matrix);
    std::vector<std::vector<float> > blobToMatrix(const std::vector<char>& blob);

    // New helper functions for 1D vector BLOB conversion
    std::vector<char> vectorToBlob(const std::vector<float>& vec);
    std::vector<float> blobToVector(const std::vector<char>& blob);

    // NEW: Helper to create the prediction results table
    void createPredictionResultsTable();

    // Connection management methods - made public for AuthTables access
public:
    bool isConnectionHealthy();
    void reconnect();
    void ensureConnection();

    // Friend class for AuthTables to access private members
    friend class AuthTables;
};
