#ifndef API_SERVER_HPP
#define API_SERVER_HPP

#include "CoreAI3DCommon.hpp"
#include "ModuleOrchestrator.hpp"
#include "VisionModule.hpp"
#include "AudioModule.hpp"
#include "SystemModule.hpp"
#include "WebModule.hpp"
#include "MathModule.hpp"
#include "Train.hpp"
#include "Predict.hpp"
#include "Database.hpp"
#include "AuthTables.hpp"
#include "HyperparameterTuner.hpp"
#include <boost/beast.hpp>
#include <boost/asio.hpp>
#include <nlohmann/json.hpp>
#include <vector>
#include <string>
#include <memory>
#include <map>
#include <thread>
#include <atomic>

namespace beast = boost::beast;
namespace http = beast::http;
namespace net = boost::asio;
using tcp = net::ip::tcp;
using json = nlohmann::json;

class APIServer {
private:
    std::unique_ptr<ModuleOrchestrator> orchestrator;
    std::unique_ptr<Training> trainingModule;
    std::unique_ptr<Predict> predictModule;
    std::string serverName;
    bool isInitialized;
    std::atomic<bool> isRunning;
    std::unique_ptr<AuthTables> authManager;

    std::string jwtSecret;

    // Server configuration
    std::string host;
    int port;
    int numThreads;
    net::io_context ioc;
    tcp::acceptor acceptor{ioc};

    // Server methods
    void do_accept();

    // HTTP session management
    std::vector<std::unique_ptr<std::thread>> serverThreads;
    std::map<std::string, std::string> activeSessions;
    std::map<std::string, json> sessionData;

    // API configuration
    std::string apiVersion;
    std::string corsOrigin;
    int requestTimeout;
    size_t maxRequestSize;
    bool enableLogging;
    std::string logFilePath;

    // LLM configuration
    std::string llmProvider = "ollama";
    std::string llmBaseUrl = "http://localhost:11434";
    std::string llmModel = "qwen2.5:7b-instruct";
    double llmTemperature = 0.7;
    int llmMaxTokens = 512;
    std::string llmApiKey;
    // FreeLLMAPI configuration (for vision-capable models)
    std::string freellmApiUrl = "http://freellmapi:3001/v1";
    std::string freellmApiKey = "";

    // Math configuration (loaded from config.json "math" section)
    double mathPrecision = 1e-10;
    int mathMaxIterations = 1000;
    double mathConvergenceThreshold = 1e-8;
    double mathLearningRate = 0.01;
    int mathBatchSize = 32;
    int mathEpochs = 100;
    std::string mathOptimizationAlgorithm = "gradient_descent";
    std::string mathIntegrationMethod = "trapezoidal";
    std::string mathDifferentiationMethod = "finite_difference";
    std::string mathRandomDistribution = "uniform";
    double mathNumericalDerivativeStep = 1e-5;
    int mathIntegrationSteps = 1000;
    int mathRandomSeed = 42;
    std::string mathCheckpointDirectory = "checkpoints";
    std::string mathCheckpointPrefix = "model_checkpoint";
    std::string mathBestModelPrefix = "best_model";
    int mathMaxCheckpointsToKeep = 5;
    bool mathSaveOptimizerState = true;
    bool mathSaveTrainingMetadata = true;
    double mathPi = 3.14159265358979323846;
    double mathE = 2.71828182845904523536;
    double mathGoldenRatio = 1.618033988749895;
    std::unique_ptr<MathModule> mathModule;

    // Database configuration
    std::string dbHost;
    unsigned int dbPort;
    std::string dbUser;
    std::string dbPassword;
    std::string dbSchema;
    SSLMode dbSSLMode;
    bool createTables;
    std::unique_ptr<Database> database;

protected:
    // Core API processing
    virtual json processAPIRequest(const std::string& endpoint, const std::string& method, const json& requestData);
    virtual json handleVisionAPI(const std::string& action, const json& parameters);
    virtual json handleAudioAPI(const std::string& action, const json& parameters);
    virtual json handleSystemAPI(const std::string& action, const json& parameters);
    virtual json handleWebAPI(const std::string& action, const json& parameters);
    virtual json handleMathAPI(const std::string& action, const json& parameters);
    // virtual json handleHyperparameterTuningAPI(const std::string& action, const json& parameters, const std::string& method);
    virtual json handleNeuralAPI(const std::string& action, const json& parameters);
    virtual json handleOrchestratorAPI(const std::string& action, const json& parameters);
    virtual json handleSessionsAPI(const std::string& action, const json& parameters, const std::string& method);
    virtual json handleChatAPI(const std::string& action, const json& parameters, const std::string& method);
    virtual json handlePredictAPI(const std::string& action, const json& parameters, const std::string& method);
    virtual json handleTrainAPI(const std::string& action, const json& parameters, const std::string& method);
    virtual json handlePerformanceAPI(const std::string& action, const json& parameters);
    virtual json handleAPIDebug(const json& parameters);
    virtual json handleSystemDebug(const json& parameters);
    virtual json handleDatasetAPI(const std::string& action, const json& parameters, const std::string& method);

    // Authentication API handler
    virtual json handleAuthAPI(const std::string& action, const json& parameters, const std::string& method);

    // HTTP request handling
    virtual void handleRequest(http::request<http::string_body>&& req, tcp::socket socket);
    virtual json parseRequestBody(const std::string& body);
    virtual std::string createResponse(const json& responseData, unsigned int statusCode = 200);
    virtual void sendErrorResponse(tcp::socket& socket, const std::string& error, unsigned int statusCode = 400);

    // Sanitize all string values in a JSON object to remove control characters
    // and invalid UTF-8 bytes that would cause nlohmann::json::dump() to throw.
    static void sanitizeJsonStrings(json& j);

    // JWT validation for protected endpoints
    virtual bool validateJWTToken(const std::string& authHeader, int64_t& outUserId, std::string& outUsername);

public:
    void handleRequestInternal(http::request<http::string_body>&& req, tcp::socket socket);

    // Session management
    virtual std::string createSession(const std::string& clientId = "");
    virtual void destroySession(const std::string& sessionId);
    virtual bool validateSession(const std::string& sessionId);
    virtual json getSessionData(const std::string& sessionId);
    virtual void updateSessionData(const std::string& sessionId, const json& data);

    // Authentication
    virtual bool authenticateRequest(const std::string& sessionId, const json& request);
    virtual std::string generateAPIKey();
    virtual std::string generateBetaKey();
    virtual bool validateAPIKey(const std::string& apiKey);
    virtual json login(const std::string& username, const std::string& password);

public:
    // Constructor
    APIServer(const std::string& name, const std::string& host = "0.0.0.0", int port = 8080);
    virtual ~APIServer();

    // Initialization
    bool initialize(const std::string& configPath = "config.json",
                   const std::string& dbHost = "0.0.0.0",
                   unsigned int dbPort = 33060,
                   const std::string& dbUser = "user",
                   const std::string& dbPassword = "password",
                   const std::string& dbSchema = "coreai_db",
                   SSLMode dbSSLMode = SSLMode::REQUIRED,
                   bool createTables = false,
                   bool verbose = false);
    bool start();
    void stop();
    bool isServerRunning() const { return isRunning; }

    // Configuration
    void setHost(const std::string& host);
    void setPort(int port);
    void setNumThreads(int threads);
    void setAPIVersion(const std::string& version);
    void setCORSOrigin(const std::string& origin);
    void setRequestTimeout(int seconds);
    void setMaxRequestSize(size_t maxSize);
    void enableRequestLogging(bool enable);
    void setLogFile(const std::string& logPath);

    // Module integration
    bool addVisionModule(const std::string& name, std::unique_ptr<VisionModule> module);
    bool addAudioModule(const std::string& name, std::unique_ptr<AudioModule> module);
    bool addSystemModule(const std::string& name, std::unique_ptr<SystemModule> module);
    bool addWebModule(const std::string& name, std::unique_ptr<WebModule> module);
    bool addMathModule(const std::string& name, std::unique_ptr<MathModule> module);
    void setTrainingModule(std::unique_ptr<Training> training);
    void setPredictModule(std::unique_ptr<Predict> predict);
    void setLanguageProcessor(Language* lang);

    // Database configuration getters
    const std::string& getDBHost() const { return dbHost; }
    unsigned int getDBPort() const { return dbPort; }
    const std::string& getDBUser() const { return dbUser; }
    const std::string& getDBPassword() const { return dbPassword; }
    const std::string& getDBSchema() const { return dbSchema; }
    SSLMode getDBSSLMode() const { return dbSSLMode; }
    bool getCreateTables() const { return createTables; }
    Database* getDatabase() const { return database.get(); }

    // API endpoints
    struct APIEndpoint {
        std::string path;
        std::string method;
        std::string description;
        json parameters;
        json responseSchema;
        std::string module;
        std::string action;
    };

    // Vision API endpoints
    json visionClassify(const std::string& sessionId, const std::string& imagePath, const std::string& moduleName = "default");
    json visionDetectObjects(const std::string& sessionId, const std::string& imagePath, const std::string& moduleName = "default");
    json visionOCR(const std::string& sessionId, const std::string& imagePath, const std::string& moduleName = "default");
    json visionAnalyzeFaces(const std::string& sessionId, const std::string& imagePath, const std::string& moduleName = "default");
    json visionProcessVideo(const std::string& sessionId, const std::string& videoPath, const std::string& moduleName = "default");

    // Audio API endpoints
    json audioSpeechToText(const std::string& sessionId, const std::string& audioPath, const std::string& moduleName = "default");
    json audioTextToSpeech(const std::string& sessionId, const std::string& text, const std::string& voice = "default", const std::string& moduleName = "default");
    json audioAnalyze(const std::string& sessionId, const std::string& audioPath, const std::string& moduleName = "default");
    json audioProcess(const std::string& sessionId, const std::string& audioPath, const std::string& effects, const std::string& moduleName = "default");

    // System API endpoints
    json systemGetProcesses(const std::string& sessionId);
    json systemStartApplication(const std::string& sessionId, const std::string& appName, const std::vector<std::string>& args = {});
    json systemAutomateTask(const std::string& sessionId, const std::string& taskType, const json& parameters);
    json systemGetSystemMetrics(const std::string& sessionId);
    json systemCaptureScreen(const std::string& sessionId, const std::string& outputPath = "");

    // Automation task implementations
    json performFileBackup(const std::string& sourcePath, const std::string& destPath, bool compress);
    json performSystemCleanup(const std::string& cleanupType, bool force);
    json performLogRotation(const std::string& logPath, int maxSize, int keepFiles);
    json performServiceRestart(const std::string& serviceName);
    json performDiskSpaceCheck(const std::string& path, int thresholdPercent);
    json performNetworkTest(const std::string& target, int timeout);
    json performProcessMonitor(const std::string& processName, int maxMemory, int maxCpu);
    json performCustomScript(const std::string& scriptPath, const std::vector<std::string>& args, int timeout);

    // Web API endpoints
    json webSearch(const std::string& sessionId, const std::string& query, int maxResults = 10);
    json webExtractContent(const std::string& sessionId, const std::string& url);
    json webGetNews(const std::string& sessionId, const std::string& topic, int maxArticles = 10);
    json webAnalyzeSentiment(const std::string& sessionId, const std::string& content);

    // Math API endpoints
    json mathCalculate(const std::string& sessionId, const std::string& expression);
    json mathOptimize(const std::string& sessionId, const std::string& objective, const std::vector<float>& initialGuess);
    json mathStatistics(const std::string& sessionId, const std::vector<float>& data);
    json mathMatrixOperation(const std::string& sessionId, const std::string& operation, const std::string& matrixName, const json& parameters);

    // Neural API endpoints
    json neuralGetTopology(const std::string& sessionId);
    json neuralGetActivity(const std::string& sessionId);

    // Neural API helper methods
    json getNeuralTopology();
    json getNeuralActivity();

    // Orchestrator API endpoints
    json orchestratorSubmitTask(const std::string& sessionId, const std::string& taskType, const std::string& description, const json& parameters);
    json orchestratorGetTaskStatus(const std::string& sessionId, const std::string& taskId);
    json orchestratorGetSystemState(const std::string& sessionId);
    json orchestratorProcessMultiModal(const std::string& sessionId, const std::string& contentType, const std::string& content, const std::vector<std::string>& analysisTypes);

    // Batch processing
    json batchProcess(const std::string& sessionId, const std::vector<json>& requests);
    json batchVisionProcess(const std::string& sessionId, const std::vector<std::string>& imagePaths, const std::vector<std::string>& operations);
    json batchAudioProcess(const std::string& sessionId, const std::vector<std::string>& audioPaths, const std::vector<std::string>& operations);

    // Real-time processing
    json startRealTimeProcessing(const std::string& sessionId, const std::string& processingType, const json& parameters);
    json stopRealTimeProcessing(const std::string& sessionId, const std::string& processingType);
    json getRealTimeResults(const std::string& sessionId, const std::string& processingType);

    // File upload/download
    json uploadFile(const std::string& sessionId, const std::string& filePath, const std::string& fileType);
    json downloadFile(const std::string& sessionId, const std::string& fileId, const std::string& downloadPath);
    json listUploadedFiles(const std::string& sessionId);

    // Status and information
    json getAPIStatus();
    json getModuleStatus(const std::string& moduleName);
    json getAllModulesStatus();
    json getAPIEndpoints();
    json getAPIVersion();

    // Performance API endpoints
    json runPerformanceTest(const std::string& sessionId, const std::string& testType, int duration, int iterations, int concurrency);
    json runLoadTest(const std::string& sessionId, int concurrentUsers, int duration, int rampUpTime,
                    const std::string& endpoint, const std::string& method = "GET",
                    const json& headers = json::object(), const json& body = json::object());

    // Performance test implementations
    double runCPUTest(int duration, int iterations, int concurrency, std::vector<double>& operationTimes);
    double runMemoryTest(int duration, int iterations, int concurrency, std::vector<double>& operationTimes);
    double runDiskTest(int duration, int iterations, int concurrency, std::vector<double>& operationTimes);
    double runNetworkTest(int duration, int iterations, int concurrency, std::vector<double>& operationTimes);

    // Logging and monitoring
    json getRequestLogs(const std::string& sessionId, int limit = 100);
    json getPerformanceMetrics(const std::string& sessionId);
    json getErrorLogs(const std::string& sessionId, int limit = 50);

    // Utility functions
    std::string getFileExtension(const std::string& filename);
    std::string generateUniqueId();
    std::string getTimestampString();
    json createSuccessResponse(const std::string& message, const json& data = json::object());
    json createErrorResponse(const std::string& error, int errorCode = 400, const json& details = json::object());

    // Server management
    void restartServer();
    void reloadConfiguration();
    bool isHealthy();
    size_t getActiveConnections();
    size_t getTotalRequests();
};

#endif // API_SERVER_HPP