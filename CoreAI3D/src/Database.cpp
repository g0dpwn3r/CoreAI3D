#include "Database.hpp"
#include <cstdint>
#include <chrono>
#include <sstream>
#include <iomanip>

// Constructor
Database::Database(const std::string& host, unsigned int port,
    const std::string& user, const std::string& password,
    const std::string& schemaName, SSLMode ssl, bool createTables, bool verbose)
    : dbHost(host), dbPort(port), dbUser(user), dbPassword(password),
      dbSchema(schemaName), sslMode(ssl), verbose(verbose)
{
#ifdef USE_MYSQL
    try {
        if (verbose) { std::cout << "DEBUG: Starting database initialization..." << std::endl; }
        if (verbose) {
            std::cout << "DEBUG: Connection parameters - Host: " << host << ", Port: " << port
                      << ", User: " << user << ", Schema: " << schemaName << std::endl;
        }

        // Convert SSLMode enum to mysqlx::SSLMode
        mysqlx::SSLMode mysqlSslMode;
        switch (sslMode) {
            case SSLMode::DISABLED:
                mysqlSslMode = mysqlx::SSLMode::DISABLED;
                if (verbose) { std::cout << "DEBUG: SSL mode set to DISABLED" << std::endl; }
                break;
            case SSLMode::REQUIRED:
                mysqlSslMode = mysqlx::SSLMode::REQUIRED;
                if (verbose) { std::cout << "DEBUG: SSL mode set to REQUIRED" << std::endl; }
                break;
            case SSLMode::VERIFY_CA:
                mysqlSslMode = mysqlx::SSLMode::VERIFY_CA;
                if (verbose) { std::cout << "DEBUG: SSL mode set to VERIFY_CA" << std::endl; }
                break;
            case SSLMode::VERIFY_IDENTITY:
                mysqlSslMode = mysqlx::SSLMode::VERIFY_IDENTITY;
                if (verbose) { std::cout << "DEBUG: SSL mode set to VERIFY_IDENTITY" << std::endl; }
                break;
            default:
                mysqlSslMode = mysqlx::SSLMode::REQUIRED;
                if (verbose) { std::cout << "DEBUG: SSL mode defaulted to REQUIRED" << std::endl; }
                break;
        }

        // First, connect without schema to create it if it doesn't exist.
        // MySQL (and especially the X Plugin on port 33060) can still be finishing
        // its startup when we attempt this, producing a transient
        // "Connection refused" (CDK Error: generic:111). Retry a few times before
        // giving up so we survive the container startup race condition.
        if (verbose) { std::cout << "DEBUG: Attempting temporary connection to create database..." << std::endl; }
        {
            const int maxRetries = 30;
            const auto retryDelay = std::chrono::seconds(2);
            bool tempConnected = false;

            // A transient connection error means MySQL / the X Plugin isn't
            // accepting connections yet; we should wait and retry rather than fail.
            auto isTransientConnError = [](const std::string& msg) {
                return msg.find("Connection refused") != std::string::npos ||
                       msg.find("Can't connect")     != std::string::npos ||
                       msg.find("generic:111")       != std::string::npos;
            };

            for (int attempt = 1; attempt <= maxRetries && !tempConnected; ++attempt) {
                try {
                    mysqlx::SessionSettings tempSettings(
                        mysqlx::SessionOption::HOST, host,
                        mysqlx::SessionOption::PORT, port,
                        mysqlx::SessionOption::USER, user,
                        mysqlx::SessionOption::PWD, password
                    );
                    tempSettings.set(mysqlx::SessionOption::SSL_MODE, mysqlSslMode);
                    mysqlx::Session tempSession(tempSettings);
                    tempSession.sql("SET NAMES utf8mb4").execute();
                    if (verbose) { std::cout << "DEBUG: Temporary session created successfully" << std::endl; }

                    std::string createDbQuery = "CREATE DATABASE IF NOT EXISTS " + schemaName;
                    if (verbose) { std::cout << "DEBUG: Executing query: " << createDbQuery << std::endl; }
                    tempSession.sql(createDbQuery).execute();
                    if (verbose) { std::cout << "DEBUG: Database creation query executed successfully" << std::endl; }

                    tempSession.close();
                    if (verbose) { std::cout << "DEBUG: Temporary session closed" << std::endl; }
                    tempConnected = true;
                } catch (const std::exception& tempEx) {
                    // mysqlx::Error derives from std::exception, so both are handled here.
                    std::string errorMsg = tempEx.what();
                    if (errorMsg.find("Broken pipe") != std::string::npos ||
                        errorMsg.find("unexpected message") != std::string::npos) {
                        // Recoverable handshake glitch; let the main connection retry.
                        if (verbose) { std::cerr << "DEBUG: Connection issue detected (" << errorMsg << "). This may be due to network issues or MySQL server configuration." << std::endl; }
                        if (verbose) { std::cerr << "DEBUG: Trying to continue with main connection attempt..." << std::endl; }
                        tempConnected = true;
                    } else if (isTransientConnError(errorMsg)) {
                        // MySQL not ready yet - wait and retry.
                        if (verbose) {
                            std::cerr << "DEBUG: MySQL not ready yet (attempt " << attempt << "/" << maxRetries
                                      << "): " << errorMsg << ". Retrying in "
                                      << retryDelay.count() << "s..." << std::endl;
                        }
                        if (attempt == maxRetries) {
                            throw std::runtime_error("Failed to create temporary database session after "
                                + std::to_string(maxRetries) + " attempts: " + errorMsg);
                        }
                        std::this_thread::sleep_for(retryDelay);
                    } else {
                        if (verbose) { std::cerr << "DEBUG: Temporary session creation failed: " << errorMsg << std::endl; }
                        throw std::runtime_error("Failed to create temporary database session: " + errorMsg);
                    };
                };
            };
        };

        // Now establish connection to the specific schema
        if (verbose) { std::cout << "DEBUG: Attempting main connection to schema..." << std::endl; }
        try {
            mysqlx::SessionSettings mainSettings(
                mysqlx::SessionOption::HOST, host,
                mysqlx::SessionOption::PORT, port,
                mysqlx::SessionOption::USER, user,
                mysqlx::SessionOption::PWD, password,
                mysqlx::SessionOption::DB, schemaName
            );
            mainSettings.set(mysqlx::SessionOption::SSL_MODE, mysqlSslMode);
            session = std::make_unique<mysqlx::Session>(mainSettings);
            session->sql("SET NAMES utf8mb4").execute();
            if (verbose) { std::cout << "DEBUG: Main session created successfully" << std::endl; }
            std::cout << "Database connection established successfully to " << host << ":" << port << "/" << schemaName << std::endl;
        } catch (const mysqlx::Error& mysqlEx) {
            // Handle MySQL-specific errors more gracefully
            std::string errorMsg = mysqlEx.what();
            if (errorMsg.find("Broken pipe") != std::string::npos ||
                errorMsg.find("unexpected message") != std::string::npos) {
                if (verbose) { std::cerr << "DEBUG: Connection issue detected (" << errorMsg << "). This may be due to network issues or MySQL server configuration." << std::endl; }
                if (verbose) { std::cerr << "DEBUG: Trying alternative connection method..." << std::endl; }

                // Try connecting without specifying schema first, then switch
                try {
                    mysqlx::SessionSettings altSettings(
                        mysqlx::SessionOption::HOST, host,
                        mysqlx::SessionOption::PORT, port,
                        mysqlx::SessionOption::USER, user,
                        mysqlx::SessionOption::PWD, password
                    );
                    altSettings.set(mysqlx::SessionOption::SSL_MODE, mysqlSslMode);
                    mysqlx::Session tempSession(altSettings);
                    tempSession.sql("SET NAMES utf8mb4").execute();
                    tempSession.sql("USE " + schemaName).execute();
                    session = std::make_unique<mysqlx::Session>(altSettings);
                    if (verbose) { std::cout << "DEBUG: Alternative connection method successful" << std::endl; }
                    std::cout << "Database connection established successfully to " << host << ":" << port << "/" << schemaName << std::endl;
                } catch (const std::exception& altEx) {
                    if (verbose) { std::cerr << "DEBUG: Alternative connection method also failed: " << altEx.what() << std::endl; }
                    throw std::runtime_error("Failed to create main database session: " + errorMsg);
                };
            } else {
                if (verbose) { std::cerr << "DEBUG: Main session creation failed: " << errorMsg << std::endl; }
                throw std::runtime_error("Failed to create main database session: " + errorMsg);
            };
        } catch (const std::exception& sessionEx) {
            if (verbose) { std::cerr << "DEBUG: Main session creation failed: " << sessionEx.what() << std::endl; }
            throw std::runtime_error("Failed to create main database session: " + std::string(sessionEx.what()));
        };

        // Create tables if they don't exist and createTables is true
        if (createTables) {
            if (verbose) { std::cout << "DEBUG: Creating database tables..." << std::endl; }
            this->createTables();
            if (verbose) { std::cout << "DEBUG: Database tables created successfully" << std::endl; }
        };
    } catch (const std::exception& ex) {
        std::cerr << "Database initialization error: " << ex.what() << std::endl;
        throw std::runtime_error("Failed to initialize database: " + std::string(ex.what()));
    };
#else
    // Stub implementation - no actual database connection
    std::cout << "Database stub initialized (no MySQL connection)" << std::endl;
    if (createTables) {
        Database::createTables();
    };
#endif
};

// Helper to convert std::vector<std::vector<float>> to std::vector<char>
std::vector<char> Database::matrixToBlob(const std::vector<std::vector<float>>& matrix) {
    std::vector<char> blob_data;
    if (matrix.empty()) {
        int rows = 0;
        int cols = 0;
        blob_data.insert(blob_data.end(), reinterpret_cast<const char*>(&rows), reinterpret_cast<const char*>(&rows) + sizeof(int));
        blob_data.insert(blob_data.end(), reinterpret_cast<const char*>(&cols), reinterpret_cast<const char*>(&cols) + sizeof(int));
        return blob_data;
    };

    int rows = static_cast<int>(matrix.size());
    int cols = static_cast<int>(matrix[0].size());

    // Store dimensions
    blob_data.insert(blob_data.end(), reinterpret_cast<const char*>(&rows), reinterpret_cast<const char*>(&rows) + sizeof(int));
    blob_data.insert(blob_data.end(), reinterpret_cast<const char*>(&cols), reinterpret_cast<const char*>(&cols) + sizeof(int));

    // Store data
    for (const auto& row : matrix) {
        blob_data.insert(blob_data.end(), reinterpret_cast<const char*>(row.data()), reinterpret_cast<const char*>(row.data()) + row.size() * sizeof(float));
    };

    return blob_data;
};

std::vector<std::vector<float>> Database::blobToMatrix(const std::vector<char>& blob) {
    std::vector<std::vector<float>> matrix;
    if (blob.empty()) {
        return matrix;
    };

    int rows, cols;
    size_t offset = 0;

    // Read dimensions
    if (blob.size() < sizeof(int) * 2) return matrix;
    std::copy(blob.data() + offset, blob.data() + offset + sizeof(int), reinterpret_cast<char*>(&rows));
    offset += sizeof(int);
    std::copy(blob.data() + offset, blob.data() + offset + sizeof(int), reinterpret_cast<char*>(&cols));
    offset += sizeof(int);

    if (rows <= 0 || cols <= 0) return matrix;

    matrix.resize(rows, std::vector<float>(cols));

    // Read data
    for (int i = 0; i < rows; ++i) {
        if (offset + cols * sizeof(float) > blob.size()) {
            std::cerr << "Error: Blob data truncated for matrix. Expected " << cols * sizeof(float) << " bytes, got " << (blob.size() - offset) << std::endl;
            return std::vector<std::vector<float>>();
        };
        std::copy(blob.data() + offset, blob.data() + offset + cols * sizeof(float), reinterpret_cast<char*>(matrix[i].data()));
        offset += cols * sizeof(float);
    };
    return matrix;
};

// Helper to convert std::vector<float> to std::vector<char>
std::vector<char> Database::vectorToBlob(const std::vector<float>& vec) {
    std::vector<char> blob_data;
    int size = static_cast<int>(vec.size());

    // Store size
    blob_data.insert(blob_data.end(), reinterpret_cast<const char*>(&size), reinterpret_cast<const char*>(&size) + sizeof(int));

    // Store data
    blob_data.insert(blob_data.end(), reinterpret_cast<const char*>(vec.data()), reinterpret_cast<const char*>(vec.data()) + size * sizeof(float));

    return blob_data;
};

// Helper to convert std::vector<char> to std::vector<float>
std::vector<float> Database::blobToVector(const std::vector<char>& blob) {
    std::vector<float> vec;
    if (blob.empty()) {
        return vec;
    };

    int size;
    size_t offset = 0;

    // Read size
    if (blob.size() < sizeof(int)) return vec;
    std::copy(blob.data() + offset, blob.data() + offset + sizeof(int), reinterpret_cast<char*>(&size));
    offset += sizeof(int);

    if (size <= 0) return vec;

    vec.resize(size);

    // Read data
    if (offset + size * sizeof(float) > blob.size()) {
        std::cerr << "Error: Blob data truncated for vector. Expected " << size * sizeof(float) << " bytes, got " << (blob.size() - offset) << std::endl;
        return std::vector<float>();
    };
    std::copy(blob.data() + offset, blob.data() + offset + size * sizeof(float), reinterpret_cast<char*>(vec.data()));
    offset += size * sizeof(float);

    return vec;
};

void Database::createPredictionResultsTable() {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".prediction_results ("
                       "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                       "dataset_id BIGINT NOT NULL,"
                       "sample_index INT NOT NULL,"
                       "input_features BLOB,"
                       "actual_targets BLOB,"
                       "predicted_targets BLOB,"
                       "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                       "INDEX idx_dataset_sample (dataset_id, sample_index)"
                       ")").execute();
        std::cout << "Created prediction_results table in schema " << dbSchema << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error creating prediction_results table: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: createPredictionResultsTable() called" << std::endl;
#endif
};

void Database::createTables() {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Create datasets table with schema qualification
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".datasets ("
                       "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                       "name VARCHAR(255) NOT NULL,"
                       "description TEXT,"
                       "num_rows BIGINT NOT NULL,"
                       "num_features INT NOT NULL,"
                       "num_labels INT NOT NULL,"
                       "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                       "INDEX idx_name (name)"
                       ")").execute();

        // Create dataset_records table with schema qualification
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".dataset_records ("
                        "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                        "dataset_id BIGINT NOT NULL,"
                        "row_index INT NOT NULL,"
                        "feature_values BLOB,"
                        "label_values BLOB,"
                        "filename VARCHAR(255) DEFAULT NULL,"
                        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "INDEX idx_dataset_row (dataset_id, row_index),"
                        "INDEX idx_dataset_filename (dataset_id, filename),"
                        "FOREIGN KEY (dataset_id) REFERENCES " + dbSchema + ".datasets(id) ON DELETE CASCADE"
                        ")").execute();

        // Create ai_model_states table with schema qualification
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".ai_model_states ("
                       "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                       "dataset_id BIGINT NOT NULL,"
                       "input_data BLOB,"
                       "output_data BLOB,"
                       "hidden_data BLOB,"
                       "hidden_output_data BLOB,"
                       "hidden_error_data BLOB,"
                       "weights_hidden_input BLOB,"
                       "weights_output_hidden BLOB,"
                       "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                       "INDEX idx_dataset_time (dataset_id, created_at)"
                       ")").execute();

        // Create learning_settings table for storing training parameters
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".learning_settings ("
                       "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                       "dataset_id BIGINT NOT NULL,"
                       "learning_rate DOUBLE NOT NULL DEFAULT 0.01,"
                       "batch_size INT NOT NULL DEFAULT 32,"
                       "epochs INT NOT NULL DEFAULT 100,"
                       "momentum DOUBLE DEFAULT 0.0,"
                       "weight_decay DOUBLE DEFAULT 0.0,"
                       "dropout_rate DOUBLE DEFAULT 0.0,"
                       "optimizer VARCHAR(50) DEFAULT 'adam',"
                       "loss_function VARCHAR(50) DEFAULT 'mse',"
                       "activation_function VARCHAR(50) DEFAULT 'relu',"
                       "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                       "INDEX idx_dataset (dataset_id)"
                       ")").execute();

        // Create chat_sessions table for chat history
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".chat_sessions ("
                        "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                        "session_name VARCHAR(255) DEFAULT 'default',"
                        "user_id VARCHAR(255),"
                        "model_version VARCHAR(255),"
                        "status VARCHAR(50) DEFAULT 'active',"
                        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,"
                        "INDEX idx_session_name (session_name)"
                        ")").execute();

        // Create chat_messages table for storing individual messages
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".chat_messages ("
                        "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                        "session_id BIGINT NOT NULL,"
                        "speaker VARCHAR(50) NOT NULL,"
                        "message TEXT NOT NULL,"
                        "message_type VARCHAR(50) DEFAULT 'text',"
                        "confidence FLOAT DEFAULT 1.0,"
                        "metadata TEXT,"
                        "timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "INDEX idx_session_timestamp (session_id, timestamp),"
                        "FOREIGN KEY (session_id) REFERENCES " + dbSchema + ".chat_sessions(id) ON DELETE CASCADE"
                        ")").execute();

        // Create model_states table for storing AI model states
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".model_states ("
                       "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                       "session_id BIGINT NOT NULL,"
                       "model_state JSON NOT NULL,"
                       "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                       "INDEX idx_session_time (session_id, created_at),"
                       "FOREIGN KEY (session_id) REFERENCES " + dbSchema + ".chat_sessions(id) ON DELETE CASCADE"
                       ")").execute();

        // Create users table for authentication
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".users ("
                       "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                       "username VARCHAR(255) UNIQUE NOT NULL,"
                       "password_hash VARCHAR(255) NOT NULL,"
                       "salt VARCHAR(64) NOT NULL,"
                       "email VARCHAR(255),"
                       "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                       "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,"
                       "INDEX idx_username (username)"
                       ")").execute();

        // Create sessions table for user sessions with JWT tokens
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".sessions ("
                       "id VARCHAR(128) PRIMARY KEY,"
                       "user_id BIGINT NOT NULL,"
                       "jwt_token TEXT NOT NULL,"
                       "expires_at TIMESTAMP NOT NULL,"
                       "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                       "INDEX idx_user_expires (user_id, expires_at),"
                       "INDEX idx_expires (expires_at),"
                       "FOREIGN KEY (user_id) REFERENCES " + dbSchema + ".users(id) ON DELETE CASCADE"
                       ")").execute();

        // api_keys table is created lazily by saveAPIKey() with the correct schema.
        // See the CREATE TABLE IF NOT EXISTS in saveAPIKey().

        // Creator Identity table (Phase 1)
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".creator_identity ("
                        "id INT AUTO_INCREMENT PRIMARY KEY,"
                        "full_name VARCHAR(255) NOT NULL,"
                        "role VARCHAR(255) NOT NULL,"
                        "project VARCHAR(255) NOT NULL,"
                        "website VARCHAR(512),"
                        "github VARCHAR(512),"
                        "description TEXT,"
                        "updated_by VARCHAR(255),"
                        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"
                        ")").execute();

        // User memories table (Phase 2)
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".user_memories ("
                        "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                        "user_id VARCHAR(255) NOT NULL,"
                        "category VARCHAR(64) NOT NULL,"
                        "key_name VARCHAR(255),"
                        "content TEXT NOT NULL,"
                        "embedding JSON,"
                        "metadata TEXT,"
                        "source_conversation_id BIGINT,"
                        "confidence FLOAT DEFAULT 1.0,"
                        "verified TINYINT(1) DEFAULT 0,"
                        "is_active TINYINT(1) DEFAULT 1,"
                        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,"
                        "INDEX idx_user_category (user_id, category),"
                        "INDEX idx_user_active (user_id, is_active),"
                        "INDEX idx_category (category)"
                        ")").execute();

        // Knowledge base table (Phase 4)
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".knowledge_base ("
                        "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                        "topic VARCHAR(255) NOT NULL,"
                        "content TEXT NOT NULL,"
                        "source_url VARCHAR(1024),"
                        "source_type VARCHAR(64),"
                        "verified TINYINT(1) DEFAULT 0,"
                        "retrieval_count INT DEFAULT 0,"
                        "last_verified_at TIMESTAMP NULL,"
                        "embedding JSON,"
                        "metadata TEXT,"
                        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,"
                        "INDEX idx_topic (topic),"
                        "INDEX idx_verified (verified),"
                        "INDEX idx_source_type (source_type)"
                        ")").execute();

        // Answer feedback table (Phase 8)
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".answer_feedback ("
                        "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                        "user_id VARCHAR(255) NOT NULL,"
                        "conversation_id BIGINT NOT NULL,"
                        "message_id BIGINT NOT NULL,"
                        "rating VARCHAR(32) NOT NULL,"
                        "comment TEXT,"
                        "answer_snapshot TEXT,"
                        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "INDEX idx_user_rating (user_id, rating),"
                        "INDEX idx_conversation (conversation_id)"
                        ")").execute();

        // Project index table (Phase 7)
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".project_index ("
                        "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                        "file_path VARCHAR(1024) NOT NULL,"
                        "file_type VARCHAR(64),"
                        "language VARCHAR(64),"
                        "summary TEXT,"
                        "symbols JSON,"
                        "dependencies JSON,"
                        "last_indexed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "content_hash VARCHAR(128),"
                        "INDEX idx_file_path (file_path),"
                        "INDEX idx_language (language)"
                        ")").execute();

        // beta_keys table stores CA3D- prefixed beta keys used for coreai3d.nl registration.
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".beta_keys ("
                        "id INT AUTO_INCREMENT PRIMARY KEY,"
                        "`beta_key` VARCHAR(255) NOT NULL UNIQUE,"
                        "description TEXT NULL,"
                        "email VARCHAR(255) NULL,"
                        "max_uses INT NOT NULL DEFAULT 1,"
                        "uses INT NOT NULL DEFAULT 0,"
                        "is_active TINYINT(1) NOT NULL DEFAULT 1,"
                        "created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,"
                        "used_at TIMESTAMP NULL DEFAULT NULL,"
                        "INDEX idx_beta_key (`beta_key`),"
                        "INDEX idx_email (email)"
                        ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci").execute();

        // Convert any pre-existing beta_keys table to utf8mb4 (CREATE TABLE
        // IF NOT EXISTS does not change the charset of an existing table).
        session->sql("ALTER TABLE " + dbSchema + ".beta_keys CONVERT TO CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci").execute();

        std::cout << "Created main database tables in schema " << dbSchema << std::endl;
        createPredictionResultsTable();
    } catch (const std::exception& ex) {
        std::cerr << "Error creating tables: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: createTables() called" << std::endl;
    createPredictionResultsTable();
#endif
};

int Database::addDataset(const std::string& datasetName, const std::string& description,
    int numRows, int numFeatures, int numLabels) {
    // Validate input parameters
    if (datasetName.empty()) {
        throw std::invalid_argument("Dataset name cannot be empty");
    }
    if (numRows <= 0) {
        throw std::invalid_argument("Number of rows must be positive");
    }
    if (numFeatures <= 0) {
        throw std::invalid_argument("Number of features must be positive");
    }
    if (numLabels <= 0) {
        throw std::invalid_argument("Number of labels must be positive");
    }

    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("INSERT INTO " + dbSchema + ".datasets (name, description, num_rows, num_features, num_labels) "
                                      "VALUES (?, ?, ?, ?, ?)")
                         .bind(datasetName)
                         .bind(description)
                         .bind(numRows)
                         .bind(numFeatures)
                         .bind(numLabels)
                         .execute();

        // Get the auto-generated ID
        auto idResult = session->sql("SELECT LAST_INSERT_ID() as id").execute();
        auto row = idResult.fetchOne();
        int datasetId = static_cast<int>(row[0].get<int64_t>());

        std::cout << "Added dataset '" << datasetName << "' with ID: " << datasetId << std::endl;
        return datasetId;
    } catch (const std::exception& ex) {
        std::cerr << "Error adding dataset: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - return a dummy ID
    static int nextId = 1;
    std::cout << "Database stub: addDataset('" << datasetName << "') -> ID: " << nextId << std::endl;
    return nextId++;
#endif
};

void Database::addDatasetRecord(int& datasetId, int rowIndex,
    const std::vector<float>& featureValues,
    const std::vector<float>& labelValues) {
    // Validate input parameters
    if (datasetId <= 0) {
        throw std::invalid_argument("Dataset ID must be positive");
    }
    if (rowIndex < 0) {
        throw std::invalid_argument("Row index must be non-negative");
    }
    if (featureValues.empty()) {
        throw std::invalid_argument("Feature values cannot be empty");
    }
    if (labelValues.empty()) {
        throw std::invalid_argument("Label values cannot be empty");
    }

    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto featureBlob = vectorToBlob(featureValues);
        auto labelBlob = vectorToBlob(labelValues);

        session->sql("INSERT INTO " + dbSchema + ".dataset_records (dataset_id, row_index, feature_values, label_values) "
                         "VALUES (?, ?, ?, ?)")
                  .bind(datasetId)
                  .bind(rowIndex)
                  .bind(std::string(featureBlob.begin(), featureBlob.end()))
                  .bind(std::string(labelBlob.begin(), labelBlob.end()))
                  .execute();

        // Only log every 100th record to avoid spam during data loading
        if (rowIndex % 100 == 0) {
            std::cout << "Added dataset record for dataset " << datasetId << ", row " << rowIndex << std::endl;
        };
    } catch (const std::exception& ex) {
        std::cerr << "Error adding dataset record: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - reduce verbosity for bulk operations
    // Only log every 100th record to avoid spam during data loading
    if (rowIndex % 100 == 0) {
        std::cout << "Database stub: addDatasetRecord(datasetId=" << datasetId << ", rowIndex=" << rowIndex << ") - processing..." << std::endl;
    };
#endif
};

void Database::addDatasetRecord(int& datasetId, int rowIndex,
    const std::vector<float>& featureValues,
    const std::vector<float>& labelValues,
    const std::string& filename) {
    // Validate input parameters
    if (datasetId <= 0) {
        throw std::invalid_argument("Dataset ID must be positive");
    }
    if (rowIndex < 0) {
        throw std::invalid_argument("Row index must be non-negative");
    }
    if (featureValues.empty()) {
        throw std::invalid_argument("Feature values cannot be empty");
    }
    if (labelValues.empty()) {
        throw std::invalid_argument("Label values cannot be empty");
    }

    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto featureBlob = vectorToBlob(featureValues);
        auto labelBlob = vectorToBlob(labelValues);

        session->sql("INSERT INTO " + dbSchema + ".dataset_records (dataset_id, row_index, feature_values, label_values, filename) "
                         "VALUES (?, ?, ?, ?, ?)")
                  .bind(datasetId)
                  .bind(rowIndex)
                  .bind(std::string(featureBlob.begin(), featureBlob.end()))
                  .bind(std::string(labelBlob.begin(), labelBlob.end()))
                  .bind(filename)
                  .execute();

        // Only log every 100th record to avoid spam during data loading
        if (rowIndex % 100 == 0) {
            std::cout << "Added dataset record for dataset " << datasetId << ", row " << rowIndex << ", file " << filename << std::endl;
        };
    } catch (const std::exception& ex) {
        std::cerr << "Error adding dataset record with filename: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - reduce verbosity for bulk operations
    // Only log every 100th record to avoid spam during data loading
    if (rowIndex % 100 == 0) {
        std::cout << "Database stub: addDatasetRecord(datasetId=" << datasetId << ", rowIndex=" << rowIndex << ", filename=" << filename << ") - processing..." << std::endl;
    };
#endif
};

Database::DatasetData Database::getDataset(int& datasetId) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        DatasetData data;

        // Get dataset metadata
        auto result = session->sql("SELECT name, num_rows, num_features, num_labels FROM " + dbSchema + ".datasets WHERE id = ?")
                       .bind(datasetId)
                       .execute();

        auto row = result.fetchOne();
        if (!row) {
            throw std::runtime_error("Dataset not found with ID: " + std::to_string(datasetId));
        };

        data.datasetName = row[0].get<std::string>();
        data.numRows = static_cast<long long>(row[1].get<int64_t>());
        data.numFeatures = row[2].get<int>();
        data.numLabels = row[3].get<int>();

        // Get all records for this dataset
        auto recordsResult = session->sql("SELECT row_index, feature_values, label_values FROM " + dbSchema + ".dataset_records "
                                          "WHERE dataset_id = ? ORDER BY row_index")
                             .bind(datasetId)
                             .execute();

        mysqlx::Row recordRow;
        while ((recordRow = recordsResult.fetchOne())) {
            int rowIndex = recordRow[0].get<int>();

            // Convert BLOBs back to vectors
            auto featureBytes = recordRow[1].getRawBytes();
            std::vector<char> featureBlob(featureBytes.begin(), featureBytes.end());
            auto labelBytes = recordRow[2].getRawBytes();
            std::vector<char> labelBlob(labelBytes.begin(), labelBytes.end());

            auto featureVec = blobToVector(featureBlob);
            auto labelVec = blobToVector(labelBlob);

            // Ensure we have enough space in the vectors
            if (static_cast<size_t>(rowIndex) >= data.inputs.size()) {
                data.inputs.resize(rowIndex + 1);
                data.targets.resize(rowIndex + 1);
            };

            data.inputs[rowIndex] = featureVec;
            data.targets[rowIndex] = labelVec;
        };

        std::cout << "Loaded dataset '" << data.datasetName << "' with " << data.numRows << " rows" << std::endl;
        return data;
    } catch (const std::exception& ex) {
        std::cerr << "Error getting dataset: " << ex.what() << std::endl;
        throw;
    };
#else
    DatasetData data;
    // Stub implementation - return empty data
    data.datasetName = "stub_dataset_" + std::to_string(datasetId);
    data.numRows = 0;
    data.numFeatures = 0;
    data.numLabels = 0;
    std::cout << "Database stub: getDataset(" << datasetId << ") -> empty data" << std::endl;
    return data;
#endif
};

void Database::updateDatasetRecordLabels(int& datasetId, int rowIndex, const std::vector<float>& labelValues) {
    // Validate input parameters
    if (datasetId <= 0) {
        throw std::invalid_argument("Dataset ID must be positive");
    }
    if (rowIndex < 0) {
        throw std::invalid_argument("Row index must be non-negative");
    }
    if (labelValues.empty()) {
        throw std::invalid_argument("Label values cannot be empty");
    }

    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto labelBlob = vectorToBlob(labelValues);

        session->sql("UPDATE " + dbSchema + ".dataset_records SET label_values = ? WHERE dataset_id = ? AND row_index = ?")
                .bind(std::string(labelBlob.begin(), labelBlob.end()))
                .bind(datasetId)
                .bind(rowIndex)
                .execute();

        std::cout << "Updated labels for dataset " << datasetId << ", row " << rowIndex << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error updating dataset record labels: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: updateDatasetRecordLabels(datasetId=" << datasetId << ", rowIndex=" << rowIndex << ")" << std::endl;
#endif
};

void Database::clearDatasetRecords(long long datasetId) {
    // Validate input parameters
    if (datasetId <= 0) {
        throw std::invalid_argument("Dataset ID must be positive");
    }

    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("DELETE FROM " + dbSchema + ".dataset_records WHERE dataset_id = ?")
                .bind(datasetId)
                .execute();

        std::cout << "Cleared all records for dataset " << datasetId << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error clearing dataset records: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: clearDatasetRecords(datasetId=" << datasetId << ")" << std::endl;
#endif
};

void Database::removeDatasetFileRecords(long long datasetId, const std::string& filename) {
    // Validate input parameters
    if (datasetId <= 0) {
        throw std::invalid_argument("Dataset ID must be positive");
    }
    if (filename.empty()) {
        throw std::invalid_argument("Filename cannot be empty");
    }

    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("DELETE FROM " + dbSchema + ".dataset_records WHERE dataset_id = ? AND filename = ?")
                .bind(datasetId)
                .bind(filename)
                .execute();

        std::cout << "Removed records for file '" << filename << "' from dataset " << datasetId << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error removing dataset file records: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: removeDatasetFileRecords(datasetId=" << datasetId << ", filename=" << filename << ")" << std::endl;
#endif
};

std::vector<std::string> Database::getDatasetFiles(long long datasetId) {
    // Validate input parameters
    if (datasetId <= 0) {
        throw std::invalid_argument("Dataset ID must be positive");
    }

    std::vector<std::string> files;
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT DISTINCT filename FROM " + dbSchema + ".dataset_records WHERE dataset_id = ? AND filename IS NOT NULL ORDER BY filename")
                .bind(datasetId)
                .execute();

        mysqlx::Row row;
        while ((row = result.fetchOne())) {
            std::string filename = row[0].get<std::string>();
            files.push_back(filename);
        };

        std::cout << "Found " << files.size() << " files in dataset " << datasetId << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error getting dataset files: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - return empty list
    std::cout << "Database stub: getDatasetFiles(datasetId=" << datasetId << ") -> empty list" << std::endl;
#endif
    return files;
};

void Database::updateDatasetRowCount(long long datasetId, int newRowCount) {
    // Validate input parameters
    if (datasetId <= 0) {
        throw std::invalid_argument("Dataset ID must be positive");
    }
    if (newRowCount < 0) {
        throw std::invalid_argument("Row count must be non-negative");
    }

    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("UPDATE " + dbSchema + ".datasets SET num_rows = ? WHERE id = ?")
                .bind(newRowCount)
                .bind(datasetId)
                .execute();

        std::cout << "Updated row count for dataset " << datasetId << " to " << newRowCount << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error updating dataset row count: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: updateDatasetRowCount(datasetId=" << datasetId << ", newRowCount=" << newRowCount << ")" << std::endl;
#endif
};

void Database::saveAIModelState(int& datasetId,
    const std::vector<std::vector<float>>& inputData,
    const std::vector<std::vector<float>>& outputData,
    const std::vector<std::vector<float>>& hiddenData,
    const std::vector<float>& hiddenOutputData,
    const std::vector<float>& hiddenErrorData,
    const std::vector<std::vector<float>>& weightsHiddenInput,
    const std::vector<std::vector<float>>& weightsOutputHidden) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Convert matrices and vectors to BLOBs
        auto inputBlob = matrixToBlob(inputData);
        auto outputBlob = matrixToBlob(outputData);
        auto hiddenBlob = matrixToBlob(hiddenData);
        auto hiddenOutputBlob = vectorToBlob(hiddenOutputData);
        auto hiddenErrorBlob = vectorToBlob(hiddenErrorData);
        auto weightsHiddenInputBlob = matrixToBlob(weightsHiddenInput);
        auto weightsOutputHiddenBlob = matrixToBlob(weightsOutputHidden);

        session->sql("INSERT INTO " + dbSchema + ".ai_model_states (dataset_id, input_data, output_data, hidden_data, "
                      "hidden_output_data, hidden_error_data, weights_hidden_input, weights_output_hidden) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
                .bind(datasetId)
                .bind(std::string(inputBlob.begin(), inputBlob.end()))
                .bind(std::string(outputBlob.begin(), outputBlob.end()))
                .bind(std::string(hiddenBlob.begin(), hiddenBlob.end()))
                .bind(std::string(hiddenOutputBlob.begin(), hiddenOutputBlob.end()))
                .bind(std::string(hiddenErrorBlob.begin(), hiddenErrorBlob.end()))
                .bind(std::string(weightsHiddenInputBlob.begin(), weightsHiddenInputBlob.end()))
                .bind(std::string(weightsOutputHiddenBlob.begin(), weightsOutputHiddenBlob.end()))
                .execute();

        std::cout << "Saved AI model state for dataset " << datasetId << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error saving AI model state: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: saveAIModelState(datasetId=" << datasetId << ")" << std::endl;
#endif
};

Database::AIModelState Database::loadLatestAIModelState(int& datasetId) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        AIModelState state;

        // Get the latest model state for this dataset
        auto result = session->sql("SELECT input_data, output_data, hidden_data, hidden_output_data, "
                                    "hidden_error_data, weights_hidden_input, weights_output_hidden "
                                    "FROM " + dbSchema + ".ai_model_states WHERE dataset_id = ? "
                                    "ORDER BY created_at DESC LIMIT 1")
                       .bind(datasetId)
                       .execute();

        auto row = result.fetchOne();
        if (!row) {
            std::cout << "No AI model state found for dataset " << datasetId << std::endl;
            return state; // Return empty state
        };

        // Convert BLOBs back to matrices and vectors
        auto inputBytes = row[0].getRawBytes();
        std::vector<char> inputBlob(inputBytes.begin(), inputBytes.end());
        auto outputBytes = row[1].getRawBytes();
        std::vector<char> outputBlob(outputBytes.begin(), outputBytes.end());
        auto hiddenBytes = row[2].getRawBytes();
        std::vector<char> hiddenBlob(hiddenBytes.begin(), hiddenBytes.end());
        auto hiddenOutputBytes = row[3].getRawBytes();
        std::vector<char> hiddenOutputBlob(hiddenOutputBytes.begin(), hiddenOutputBytes.end());
        auto hiddenErrorBytes = row[4].getRawBytes();
        std::vector<char> hiddenErrorBlob(hiddenErrorBytes.begin(), hiddenErrorBytes.end());
        auto weightsHiddenInputBytes = row[5].getRawBytes();
        std::vector<char> weightsHiddenInputBlob(weightsHiddenInputBytes.begin(), weightsHiddenInputBytes.end());
        auto weightsOutputHiddenBytes = row[6].getRawBytes();
        std::vector<char> weightsOutputHiddenBlob(weightsOutputHiddenBytes.begin(), weightsOutputHiddenBytes.end());

        state.inputData = blobToMatrix(inputBlob);
        state.outputData = blobToMatrix(outputBlob);
        state.hiddenData = blobToMatrix(hiddenBlob);
        state.hiddenOutputData = blobToVector(hiddenOutputBlob);
        state.hiddenErrorData = blobToVector(hiddenErrorBlob);
        state.weightsHiddenInput = blobToMatrix(weightsHiddenInputBlob);
        state.weightsOutputHidden = blobToMatrix(weightsOutputHiddenBlob);

        std::cout << "Loaded latest AI model state for dataset " << datasetId << std::endl;
        return state;
    } catch (const std::exception& ex) {
        std::cerr << "Error loading AI model state: " << ex.what() << std::endl;
        throw;
    };
#else
    AIModelState state;
    // Stub implementation - return empty state
    std::cout << "Database stub: loadLatestAIModelState(" << datasetId << ") -> empty state" << std::endl;
    return state;
#endif
};

void Database::savePredictionResults(int& datasetId, int sampleIndex,
    const std::vector<float>& inputFeatures,
    const std::vector<float>& actualTargets,
    const std::vector<float>& predictedTargets) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Convert vectors to BLOBs
        auto inputBlob = vectorToBlob(inputFeatures);
        auto actualBlob = vectorToBlob(actualTargets);
        auto predictedBlob = vectorToBlob(predictedTargets);

        session->sql("INSERT INTO " + dbSchema + ".prediction_results (dataset_id, sample_index, input_features, actual_targets, predicted_targets) "
                      "VALUES (?, ?, ?, ?, ?)")
                .bind(datasetId)
                .bind(sampleIndex)
                .bind(std::string(inputBlob.begin(), inputBlob.end()))
                .bind(std::string(actualBlob.begin(), actualBlob.end()))
                .bind(std::string(predictedBlob.begin(), predictedBlob.end()))
                .execute();

        std::cout << "Saved prediction results for dataset " << datasetId << ", sample " << sampleIndex << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error saving prediction results: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: savePredictionResults(datasetId=" << datasetId << ", sampleIndex=" << sampleIndex << ")" << std::endl;
#endif
};

bool Database::getDatasetRecords(long long datasetId,
    std::vector<std::vector<float>>& loadedInputs,
    std::vector<std::vector<float>>& loadedTargets,
    long long& loadedNumSamples,
    int& loadedInputSize, int& loadedOutputSize) {
    // Validate input parameters
    if (datasetId <= 0) {
        throw std::invalid_argument("Dataset ID must be positive");
    }

    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Get dataset metadata first
        auto metaResult = session->sql("SELECT num_features, num_labels, num_rows FROM " + dbSchema + ".datasets WHERE id = ?")
                            .bind(datasetId)
                            .execute();

        auto metaRow = metaResult.fetchOne();
        if (!metaRow) {
            std::cerr << "Dataset not found: " << datasetId << std::endl;
            return false;
        };

        loadedInputSize = metaRow[0].get<int>();
        loadedOutputSize = metaRow[1].get<int>();
        loadedNumSamples = static_cast<long long>(metaRow[2].get<int64_t>());

        // Get all records
        auto recordsResult = session->sql("SELECT row_index, feature_values, label_values FROM " + dbSchema + ".dataset_records "
                                          "WHERE dataset_id = ? ORDER BY row_index")
                             .bind(datasetId)
                             .execute();

        loadedInputs.clear();
        loadedTargets.clear();
        loadedInputs.resize(loadedNumSamples);
        loadedTargets.resize(loadedNumSamples);

        mysqlx::Row recordRow;
        while ((recordRow = recordsResult.fetchOne())) {
            int rowIndex = recordRow[0].get<int>();

            // Convert BLOBs back to vectors
            auto featureBytes = recordRow[1].getRawBytes();
            std::vector<char> featureBlob(featureBytes.begin(), featureBytes.end());
            auto labelBytes = recordRow[2].getRawBytes();
            std::vector<char> labelBlob(labelBytes.begin(), labelBytes.end());

            loadedInputs[rowIndex] = blobToVector(featureBlob);
            loadedTargets[rowIndex] = blobToVector(labelBlob);
        };

        std::cout << "Loaded " << loadedNumSamples << " records for dataset " << datasetId << std::endl;
        return true;
    } catch (const std::exception& ex) {
        std::cerr << "Error getting dataset records: " << ex.what() << std::endl;
        return false;
    };
#else
    // Stub implementation - return false
    std::cout << "Database stub: getDatasetRecords(datasetId=" << datasetId << ")" << std::endl;
    return false;
#endif
};

// NEW: Methods for learning settings management
void Database::saveLearningSettings(int& datasetId, double learningRate, int batchSize, int epochs,
                                    double momentum, double weightDecay, double dropoutRate,
                                    const std::string& optimizer, const std::string& lossFunction,
                                    const std::string& activationFunction) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("INSERT INTO " + dbSchema + ".learning_settings (dataset_id, learning_rate, batch_size, epochs, "
                      "momentum, weight_decay, dropout_rate, optimizer, loss_function, activation_function) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
                .bind(datasetId)
                .bind(learningRate)
                .bind(batchSize)
                .bind(epochs)
                .bind(momentum)
                .bind(weightDecay)
                .bind(dropoutRate)
                .bind(optimizer)
                .bind(lossFunction)
                .bind(activationFunction)
                .execute();

        std::cout << "Saved learning settings for dataset " << datasetId << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error saving learning settings: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: saveLearningSettings(datasetId=" << datasetId << ")" << std::endl;
#endif
};

Database::LearningSettings Database::loadLearningSettings(int& datasetId) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        LearningSettings settings;

        // Get the latest learning settings for this dataset
        auto result = session->sql("SELECT learning_rate, batch_size, epochs, momentum, weight_decay, "
                                    "dropout_rate, optimizer, loss_function, activation_function "
                                    "FROM " + dbSchema + ".learning_settings WHERE dataset_id = ? "
                                    "ORDER BY created_at DESC LIMIT 1")
                       .bind(datasetId)
                       .execute();

        auto row = result.fetchOne();
        if (!row) {
            std::cout << "No learning settings found for dataset " << datasetId << ", using defaults" << std::endl;
            return LearningSettings{0.01, 32, 100, 0.0, 0.0, 0.0, "adam", "mse", "relu"}; // Return defaults
        };

        settings.learningRate = row[0].get<double>();
        settings.batchSize = row[1].get<int>();
        settings.epochs = row[2].get<int>();
        settings.momentum = row[3].get<double>();
        settings.weightDecay = row[4].get<double>();
        settings.dropoutRate = row[5].get<double>();
        settings.optimizer = row[6].get<std::string>();
        settings.lossFunction = row[7].get<std::string>();
        settings.activationFunction = row[8].get<std::string>();

        std::cout << "Loaded learning settings for dataset " << datasetId << std::endl;
        return settings;
    } catch (const std::exception& ex) {
        std::cerr << "Error loading learning settings: " << ex.what() << std::endl;
        throw;
    };
#else
    LearningSettings settings;
    // Stub implementation - return defaults
    settings.learningRate = 0.01;
    settings.batchSize = 32;
    settings.epochs = 100;
    settings.momentum = 0.0;
    settings.weightDecay = 0.0;
    settings.dropoutRate = 0.0;
    settings.optimizer = "adam";
    settings.lossFunction = "mse";
    settings.activationFunction = "relu";
    std::cout << "Database stub: loadLearningSettings(" << datasetId << ") -> default settings" << std::endl;
    return settings;
#endif
};

// API key management methods
void Database::saveAPIKey(const std::string& apiKey, const std::string& description, bool isActive) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".api_keys ("
                        "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                        "api_key VARCHAR(255) NOT NULL UNIQUE,"
                        "description TEXT,"
                        "is_active BOOLEAN DEFAULT TRUE,"
                        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
                        "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,"
                        "INDEX idx_api_key (api_key),"
                        "INDEX idx_active (is_active)"
                        ")").execute();

        session->sql("INSERT INTO " + dbSchema + ".api_keys (api_key, description, is_active) VALUES (?, ?, ?) "
                        "ON DUPLICATE KEY UPDATE description = VALUES(description), is_active = VALUES(is_active), updated_at = CURRENT_TIMESTAMP")
                    .bind(apiKey)
                    .bind(description)
                    .bind(isActive)
                    .execute();

        std::cout << "Saved API key: " << apiKey.substr(0, 8) << "..." << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error saving API key: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: saveAPIKey('" << apiKey.substr(0, 8) << "...')" << std::endl;
#endif
};

bool Database::validateAPIKey(const std::string& apiKey) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT COUNT(*) FROM " + dbSchema + ".api_keys WHERE api_key = ? AND is_active = TRUE")
                        .bind(apiKey)
                        .execute();

        auto row = result.fetchOne();
        if (row) {
            return row[0].get<int64_t>() > 0;
        };
        return false;
    } catch (const std::exception& ex) {
        std::cerr << "Error validating API key: " << ex.what() << std::endl;
        return false;
    };
#else
    // Stub implementation - accept any non-empty key
    std::cout << "Database stub: validateAPIKey('" << apiKey.substr(0, 8) << "...') -> " << (!apiKey.empty()) << std::endl;
    return !apiKey.empty();
#endif
};

void Database::deactivateAPIKey(const std::string& apiKey) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("UPDATE " + dbSchema + ".api_keys SET is_active = FALSE, updated_at = CURRENT_TIMESTAMP WHERE api_key = ?")
                    .bind(apiKey)
                    .execute();

        std::cout << "Deactivated API key: " << apiKey.substr(0, 8) << "..." << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error deactivating API key: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: deactivateAPIKey('" << apiKey.substr(0, 8) << "...')" << std::endl;
#endif
};

std::vector<std::pair<std::string, std::string>> Database::getAPIKeys() {
    ensureConnection();
    std::vector<std::pair<std::string, std::string>> keys;
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT api_key, description FROM " + dbSchema + ".api_keys WHERE is_active = TRUE ORDER BY created_at DESC")
                        .execute();

        mysqlx::Row row;
        while ((row = result.fetchOne())) {
            std::string apiKey = row[0].get<std::string>();
            std::string description = row[1].get<std::string>();
            keys.emplace_back(apiKey, description);
        };
    } catch (const std::exception& ex) {
        std::cerr << "Error getting API keys: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - return empty list
    std::cout << "Database stub: getAPIKeys() -> empty list" << std::endl;
#endif
    return keys;
};

// Beta key management methods
void Database::saveBetaKey(const std::string& key, const std::string& description,
                           const std::string& email, const std::string& expires_at,
                           int max_uses) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("CREATE TABLE IF NOT EXISTS " + dbSchema + ".beta_keys ("
                        "id INT AUTO_INCREMENT PRIMARY KEY,"
                        "`beta_key` VARCHAR(255) NOT NULL UNIQUE,"
                        "description TEXT NULL,"
                        "email VARCHAR(255) NULL,"
                        "max_uses INT NOT NULL DEFAULT 1,"
                        "uses INT NOT NULL DEFAULT 0,"
                        "is_active TINYINT(1) NOT NULL DEFAULT 1,"
                        "created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,"
                        "used_at TIMESTAMP NULL DEFAULT NULL,"
                        "INDEX idx_beta_key (`beta_key`),"
                        "INDEX idx_email (email)"
                        ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci").execute();

        // Convert any pre-existing beta_keys table to utf8mb4.
        session->sql("ALTER TABLE " + dbSchema + ".beta_keys CONVERT TO CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci").execute();

        // Sanitize all string inputs before storing — prevents dirty UTF-8 from
        // ever entering the database and later crashing nlohmann::json::dump().
        session->sql("INSERT INTO " + dbSchema + ".beta_keys (`beta_key`, description, email, expires_at, max_uses, uses, is_active) "
                        "VALUES (?, ?, ?, ?, ?, 0, TRUE) "
                        "ON DUPLICATE KEY UPDATE description = VALUES(description), email = VALUES(email), "
                        "expires_at = VALUES(expires_at), max_uses = VALUES(max_uses), is_active = VALUES(is_active)")
                    .bind(to_valid_utf8(key))
                    .bind(to_valid_utf8(description))
                    .bind(to_valid_utf8(email))
                    .bind(to_valid_utf8(expires_at))
                    .bind(max_uses)
                    .execute();

        std::cout << "Saved beta key: " << key.substr(0, 8) << "..." << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error saving beta key: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: saveBetaKey('" << key.substr(0, 8) << "...')" << std::endl;
#endif
};

std::vector<Database::BetaKeyInfo> Database::getBetaKeys() {
    ensureConnection();
    std::vector<BetaKeyInfo> keys;
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT id, `beta_key`, description, email, max_uses, uses, "
                                    "is_active, created_at, used_at FROM " + dbSchema +
                                    ".beta_keys ORDER BY created_at DESC")
                        .execute();

        mysqlx::Row row;
        while ((row = result.fetchOne())) {
            BetaKeyInfo info;
            try {
                info.id = std::to_string(row[0].get<int64_t>());
                info.key = row[1].isNull() ? "" : to_valid_utf8(row[1].get<std::string>());
                info.description = row[2].isNull() ? "" : to_valid_utf8(row[2].get<std::string>());
                info.email = row[3].isNull() ? "" : to_valid_utf8(row[3].get<std::string>());
                info.max_uses = row[4].get<int32_t>();
                info.uses = row[5].get<int32_t>();
                info.is_active = row[6].get<bool>();
                info.created_at = row[7].isNull() ? "" : to_valid_utf8(row[7].get<std::string>());
                info.used_at = row[8].isNull() ? "" : to_valid_utf8(row[8].get<std::string>());
                keys.push_back(info);
            } catch (const std::exception& ex) {
                // One dirty row must never break the entire list — skip it and
                // continue with the next row so the UI always gets a clean array.
                std::cerr << "Warning: skipping dirty beta key row: " << ex.what() << std::endl;
                continue;
            }
        };
    } catch (const std::exception& ex) {
        std::cerr << "Error getting beta keys: " << ex.what() << std::endl;
        // Return whatever we have (possibly empty) — never throw from the list
        // endpoint so the desktop GUI table always renders.
    };
#else
    // Stub implementation - return empty list
    std::cout << "Database stub: getBetaKeys() -> empty list" << std::endl;
#endif
    return keys;
};

bool Database::validateBetaKey(const std::string& key) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Sanitize the key before comparison to handle UTF-8/BOM issues from client input
        std::string sanitizedKey = to_valid_utf8(key);
        // Trim whitespace that might come from copy-paste or file reading
        sanitizedKey.erase(0, sanitizedKey.find_first_not_of(" \t\n\r"));
        sanitizedKey.erase(sanitizedKey.find_last_not_of(" \t\n\r") + 1);

        auto result = session->sql("SELECT COUNT(*) FROM " + dbSchema + ".beta_keys "
                                    "WHERE `beta_key` = ? AND is_active = TRUE AND used_at IS NULL "
                                    "AND (expires_at IS NULL OR expires_at > NOW()) "
                                    "AND uses < max_uses")
                        .bind(sanitizedKey)
                        .execute();

        auto row = result.fetchOne();
        if (row) {
            return row[0].get<int64_t>() > 0;
        };
        return false;
    } catch (const std::exception& ex) {
        std::cerr << "Error validating beta key: " << ex.what() << std::endl;
        return false;
    };
#else
    // Stub implementation - accept any non-empty key
    std::string sanitizedKey = to_valid_utf8(key);
    sanitizedKey.erase(0, sanitizedKey.find_first_not_of(" \t\n\r"));
    sanitizedKey.erase(sanitizedKey.find_last_not_of(" \t\n\r") + 1);
    std::cout << "Database stub: validateBetaKey('" << sanitizedKey.substr(0, 8) << "...') -> " << (!sanitizedKey.empty()) << std::endl;
    return !sanitizedKey.empty();
#endif
};

bool Database::useBetaKey(const std::string& key, const std::string& userId) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Sanitize the key before comparison to handle UTF-8/BOM issues from client input
        std::string sanitizedKey = to_valid_utf8(key);
        sanitizedKey.erase(0, sanitizedKey.find_first_not_of(" \t\n\r"));
        sanitizedKey.erase(sanitizedKey.find_last_not_of(" \t\n\r") + 1);

        auto result = session->sql("UPDATE " + dbSchema + ".beta_keys "
                                    "SET used_at = CURRENT_TIMESTAMP, is_active = FALSE "
                                    "WHERE `beta_key` = ? AND used_at IS NULL AND is_active = TRUE")
                        .bind(sanitizedKey)
                        .execute();

        return result.getAffectedItemsCount() > 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error using beta key: " << ex.what() << std::endl;
        return false;
    };
#else
    // Stub implementation
    std::string sanitizedKey = to_valid_utf8(key);
    sanitizedKey.erase(0, sanitizedKey.find_first_not_of(" \t\n\r"));
    sanitizedKey.erase(sanitizedKey.find_last_not_of(" \t\n\r") + 1);
    std::cout << "Database stub: useBetaKey('" << sanitizedKey.substr(0, 8) << "...', userId=" << userId << ")" << std::endl;
    return !sanitizedKey.empty() && !userId.empty();
#endif
};

void Database::deactivateBetaKey(const std::string& key) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Sanitize the key before comparison to handle UTF-8/BOM issues from client input
        std::string sanitizedKey = to_valid_utf8(key);
        sanitizedKey.erase(0, sanitizedKey.find_first_not_of(" \t\n\r"));
        sanitizedKey.erase(sanitizedKey.find_last_not_of(" \t\n\r") + 1);

        session->sql("UPDATE " + dbSchema + ".beta_keys "
                        "SET is_active = FALSE WHERE `beta_key` = ?")
                    .bind(sanitizedKey)
                    .execute();

        std::cout << "Deactivated beta key: " << sanitizedKey.substr(0, 8) << "..." << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error deactivating beta key: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::string sanitizedKey = to_valid_utf8(key);
    sanitizedKey.erase(0, sanitizedKey.find_first_not_of(" \t\n\r"));
    sanitizedKey.erase(sanitizedKey.find_last_not_of(" \t\n\r") + 1);
    std::cout << "Database stub: deactivateBetaKey('" << sanitizedKey.substr(0, 8) << "...')" << std::endl;
#endif
};

std::string Database::getBetaKeyStatus(const std::string& key) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Sanitize the key before comparison to handle UTF-8/BOM issues from client input
        std::string sanitizedKey = to_valid_utf8(key);
        sanitizedKey.erase(0, sanitizedKey.find_first_not_of(" \t\n\r"));
        sanitizedKey.erase(sanitizedKey.find_last_not_of(" \t\n\r") + 1);

        auto result = session->sql("SELECT is_active, used_at, expires_at, uses, max_uses FROM " + dbSchema + ".beta_keys WHERE `beta_key` = ?")
                        .bind(sanitizedKey)
                        .execute();
        auto row = result.fetchOne();
        if (row) {
            bool isActive = row[0].get<bool>();
            bool isUsed = !row[1].isNull();
            // Get current timestamp for expiration check
            auto now = std::chrono::system_clock::now();
            auto time_t = std::chrono::system_clock::to_time_t(now);
            std::stringstream ss;
            ss << std::put_time(std::gmtime(&time_t), "%Y-%m-%d %H:%M:%S");
            std::string currentTimestamp = ss.str();

            bool isExpired = !row[2].isNull() && row[2].get<std::string>() < currentTimestamp;
            int uses = row[3].get<int>();
            int maxUses = row[4].get<int>();
            
            if (!isActive) return "key_revoked";
            else if (isUsed) return "key_already_used";
            else if (isExpired) return "key_expired";
            else if (uses >= maxUses && maxUses > 0) return "key_max_uses_exceeded";
            else return "valid";
        } else {
            return "key_not_found";
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error getting beta key status: " << ex.what() << std::endl;
        return "key_invalid";
    };
#else
    // Stub implementation
    std::string sanitizedKey = to_valid_utf8(key);
    sanitizedKey.erase(0, sanitizedKey.find_first_not_of(" \t\n\r"));
    sanitizedKey.erase(sanitizedKey.find_last_not_of(" \t\n\r") + 1);
    std::cout << "Database stub: getBetaKeyStatus('" << sanitizedKey.substr(0, 8) << "...')" << std::endl;
    return !sanitizedKey.empty() ? "valid" : "key_invalid";
#endif
};

// Chat history management methods
void Database::ensureChatSessionExists(int sessionId, const std::string& sessionName) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Check if session exists
        auto result = session->sql("SELECT COUNT(*) FROM " + dbSchema + ".chat_sessions WHERE id = ?")
                        .bind(sessionId)
                        .execute();
        auto row = result.fetchOne();
        
        if (row[0].get<int>() == 0) {
            // Create the session if it doesn't exist
            std::string name = sessionName.empty() ? "session_" + std::to_string(sessionId) : sessionName;
            session->sql("INSERT INTO " + dbSchema + ".chat_sessions (id, session_name, user_id, model_version, status) "
                        "VALUES (?, ?, 'anonymous', 'v1', 'active')")
                    .bind(sessionId)
                    .bind(name)
                    .execute();
            std::cout << "Created chat session " << sessionId << " (" << name << ")" << std::endl;
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error ensuring chat session exists: " << ex.what() << std::endl;
        throw;
    }
#else
    // Stub implementation
    std::cout << "Database stub: ensureChatSessionExists(" << sessionId << ")" << std::endl;
#endif
};

void Database::saveChatMessage(int sessionId, const std::string& speaker, const std::string& message) {
    ensureChatSessionExists(sessionId);
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("INSERT INTO " + dbSchema + ".chat_messages (session_id, speaker, message) VALUES (?, ?, ?)")
                .bind(sessionId)
                .bind(speaker)
                .bind(message)
                .execute();

        // Update session timestamp
        session->sql("UPDATE " + dbSchema + ".chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?")
                .bind(sessionId)
                .execute();

        // Note: trainer is not available in Database class, removed verbose logging
    } catch (const std::exception& ex) {
        std::cerr << "Error saving chat message: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: saveChatMessage(sessionId=" << sessionId << ", speaker='" << speaker << "')" << std::endl;
#endif
};
// Enhanced chat message method with additional metadata
void Database::saveChatMessage(int sessionId, const std::string& role, const std::string& content,
                              const std::string& messageType, float confidence, const std::string& metadata) {
    ensureChatSessionExists(sessionId);
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("INSERT INTO " + dbSchema + ".chat_messages (session_id, speaker, message, message_type, confidence, metadata) "
                     "VALUES (?, ?, ?, ?, ?, ?)")
                .bind(sessionId)
                .bind(role)
                .bind(content)
                .bind(messageType)
                .bind(confidence)
                .bind(metadata)
                .execute();

        // Update session timestamp
        session->sql("UPDATE " + dbSchema + ".chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?")
                .bind(sessionId)
                .execute();

        // Note: trainer is not available in Database class, removed verbose logging
    } catch (const std::exception& ex) {
        std::cerr << "Error saving enhanced chat message: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: saveChatMessage(sessionId=" << sessionId << ", role='" << role << "', messageType='" << messageType << "')" << std::endl;
#endif
};

// Get chat messages with full metadata
std::vector<Database::ChatMessage> Database::getChatMessages(int sessionId, int limit) {
    ensureConnection();
    std::vector<ChatMessage> messages;
#ifdef USE_MYSQL
    try {
        std::string query = "SELECT id, session_id, speaker, message, message_type, confidence, timestamp, metadata "
                           "FROM " + dbSchema + ".chat_messages WHERE session_id = ? ORDER BY timestamp DESC";
        if (limit > 0) {
            query += " LIMIT ?";
        };

        auto stmt = session->sql(query).bind(sessionId);
        if (limit > 0) {
            stmt = stmt.bind(limit);
        };

        auto result = stmt.execute();

        mysqlx::Row row;
        while ((row = result.fetchOne())) {
            ChatMessage msg;
            msg.id = static_cast<int>(row[0].get<int64_t>());
            msg.sessionId = static_cast<int>(row[1].get<int64_t>());
            msg.role = row[2].get<std::string>();
            msg.content = row[3].get<std::string>();
            msg.messageType = row[4].get<std::string>();
            msg.confidence = row[5].get<float>();
            msg.timestamp = row[6].get<std::string>();
            msg.metadata = row[7].get<std::string>();
            messages.push_back(msg);
        };

        // Reverse to get chronological order (oldest first)
        std::reverse(messages.begin(), messages.end());

        // Note: trainer is not available in Database class, removed verbose logging
    } catch (const std::exception& ex) {
        std::cerr << "Error getting chat messages: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - return empty vector
    std::cout << "Database stub: getChatMessages(sessionId=" << sessionId << ", limit=" << limit << ") -> empty messages" << std::endl;
#endif
    return messages;
};

// Clear all chat messages for a session
bool Database::clearChatMessages(int sessionId) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("DELETE FROM " + dbSchema + ".chat_messages WHERE session_id = ?")
                .bind(sessionId)
                .execute();

        // Note: trainer is not available in Database class, removed verbose logging
        return true;
    } catch (const std::exception& ex) {
        std::cerr << "Error clearing chat messages: " << ex.what() << std::endl;
        return false;
    };
#else
    // Stub implementation
    std::cout << "Database stub: clearChatMessages(sessionId=" << sessionId << ") -> true" << std::endl;
    return true;
#endif
};

// Save chat session
int Database::saveChatSession(const std::string& sessionName, const std::string& userId,
                             const std::string& modelVersion, const std::string& status) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("INSERT INTO " + dbSchema + ".chat_sessions (session_name, user_id, model_version, status) "
                                   "VALUES (?, ?, ?, ?)")
                        .bind(sessionName)
                        .bind(userId)
                        .bind(modelVersion)
                        .bind(status)
                        .execute();

        // Get the auto-generated ID
        auto idResult = session->sql("SELECT LAST_INSERT_ID() as id").execute();
        auto row = idResult.fetchOne();
        int sessionId = static_cast<int>(row[0].get<int64_t>());

        // Note: trainer is not available in Database class, removed verbose logging
        return sessionId;
    } catch (const std::exception& ex) {
        std::cerr << "Error saving chat session: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - return dummy ID
    static int nextSessionId = 1;
    std::cout << "Database stub: saveChatSession('" << sessionName << "', '" << userId << "') -> ID: " << nextSessionId << std::endl;
    return nextSessionId++;
#endif
};

std::vector<std::pair<std::string, std::string>> Database::loadChatHistory(int sessionId) {
    ensureConnection();
    std::vector<std::pair<std::string, std::string>> conversation;
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT speaker, message FROM " + dbSchema + ".chat_messages WHERE session_id = ? ORDER BY timestamp")
                       .bind(sessionId)
                       .execute();

        mysqlx::Row row;
        while ((row = result.fetchOne())) {
            std::string speaker = row[0].get<std::string>();
            std::string message = row[1].get<std::string>();
            conversation.emplace_back(speaker, message);
        };

        // Note: trainer is not available in Database class, removed verbose logging
    } catch (const std::exception& ex) {
        std::cerr << "Error loading chat history: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - return empty conversation
    std::cout << "Database stub: loadChatHistory(sessionId=" << sessionId << ") -> empty conversation" << std::endl;
#endif
    return conversation;
};

void Database::saveModelState(int sessionId, const nlohmann::json& modelState) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        std::string jsonStr = modelState.dump();
        session->sql("INSERT INTO " + dbSchema + ".model_states (session_id, model_state) VALUES (?, ?)")
                .bind(sessionId)
                .bind(jsonStr)
                .execute();

        // Note: trainer is not available in Database class, removed verbose logging
    } catch (const std::exception& ex) {
        std::cerr << "Error saving model state: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation
    std::cout << "Database stub: saveModelState(sessionId=" << sessionId << ")" << std::endl;
#endif
};

nlohmann::json Database::loadLatestModelState(int sessionId) {
    ensureConnection();
    nlohmann::json modelState;
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT model_state FROM " + dbSchema + ".model_states WHERE session_id = ? ORDER BY created_at DESC LIMIT 1")
                       .bind(sessionId)
                       .execute();

        auto row = result.fetchOne();
        if (row) {
            std::string jsonStr = row[0].get<std::string>();
            modelState = nlohmann::json::parse(jsonStr);
            // Note: trainer is not available in Database class, removed verbose logging
        } else {
            // Note: trainer is not available in Database class, removed verbose logging
        };
    } catch (const std::exception& ex) {
        std::cerr << "Error loading model state: " << ex.what() << std::endl;
        throw;
    };
#else
    // Stub implementation - return empty JSON
    std::cout << "Database stub: loadLatestModelState(sessionId=" << sessionId << ") -> empty state" << std::endl;
#endif
    return modelState;
};

// Connection management methods
bool Database::isConnectionHealthy() {
#ifdef USE_MYSQL
    if (!session) {
        return false;
    };
    try {
        // Try a simple query to check if connection is alive
        session->sql("SELECT 1").execute();
        return true;
    } catch (const std::exception& ex) {
        std::cerr << "Connection health check failed: " << ex.what() << std::endl;
        return false;
    };
#else
    // Stub implementation - always return true
    return true;
#endif
};

void Database::reconnect() {
#ifdef USE_MYSQL
    try {
        std::cout << "Attempting to reconnect to database..." << std::endl;

        // Close existing session if it exists
        if (session) {
            session->close();
            session.reset();
        };

        // Convert SSLMode enum to mysqlx::SSLMode
        mysqlx::SSLMode mysqlSslMode;
        switch (sslMode) {
            case SSLMode::DISABLED:
                mysqlSslMode = mysqlx::SSLMode::DISABLED;
                break;
            case SSLMode::REQUIRED:
                mysqlSslMode = mysqlx::SSLMode::REQUIRED;
                break;
            case SSLMode::VERIFY_CA:
                mysqlSslMode = mysqlx::SSLMode::VERIFY_CA;
                break;
            case SSLMode::VERIFY_IDENTITY:
                mysqlSslMode = mysqlx::SSLMode::VERIFY_IDENTITY;
                break;
            default:
                mysqlSslMode = mysqlx::SSLMode::REQUIRED;
                break;
        };

        // First, connect without schema to ensure database exists
        mysqlx::SessionSettings tempSettings(
            mysqlx::SessionOption::HOST, dbHost,
            mysqlx::SessionOption::PORT, dbPort,
            mysqlx::SessionOption::USER, dbUser,
            mysqlx::SessionOption::PWD, dbPassword
        );
        tempSettings.set(mysqlx::SessionOption::SSL_MODE, mysqlSslMode);
        mysqlx::Session tempSession(tempSettings);
        tempSession.sql("SET NAMES utf8mb4").execute();
        tempSession.sql("CREATE DATABASE IF NOT EXISTS " + dbSchema).execute();
        tempSession.close();

        // Now establish connection to the specific schema
        mysqlx::SessionSettings mainSettings(
            mysqlx::SessionOption::HOST, dbHost,
            mysqlx::SessionOption::PORT, dbPort,
            mysqlx::SessionOption::USER, dbUser,
            mysqlx::SessionOption::PWD, dbPassword,
            mysqlx::SessionOption::DB, dbSchema
        );
        mainSettings.set(mysqlx::SessionOption::SSL_MODE, mysqlSslMode);
        session = std::make_unique<mysqlx::Session>(mainSettings);
        session->sql("SET NAMES utf8mb4").execute();
        std::cout << "Database reconnection successful to " << dbHost << ":" << dbPort << "/" << dbSchema << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Database reconnection failed: " << ex.what() << std::endl;
        throw std::runtime_error("Failed to reconnect to database: " + std::string(ex.what()));
    };
#else
    // Stub implementation
    std::cout << "Database stub: reconnect() called" << std::endl;
#endif
};

void Database::ensureConnection() {
    if (!isConnectionHealthy()) {
        reconnect();
    };
};

// ===================================================================
// PHASE 1: Creator Identity Methods
// ===================================================================
void Database::saveCreatorIdentity(const CreatorIdentity& identity) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        // Upsert - there should only be one active creator identity
        session->sql("INSERT INTO " + dbSchema + ".creator_identity "
                     "(full_name, role, project, website, github, description, updated_by) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?) "
                     "ON DUPLICATE KEY UPDATE "
                     "full_name = VALUES(full_name), "
                     "role = VALUES(role), "
                     "project = VALUES(project), "
                     "website = VALUES(website), "
                     "github = VALUES(github), "
                     "description = VALUES(description), "
                     "updated_by = VALUES(updated_by), "
                     "updated_at = CURRENT_TIMESTAMP")
                .bind(identity.full_name)
                .bind(identity.role)
                .bind(identity.project)
                .bind(identity.website)
                .bind(identity.github)
                .bind(identity.description)
                .bind(identity.updated_by)
                .execute();
        std::cout << "Saved creator identity: " << identity.full_name << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Error saving creator identity: " << ex.what() << std::endl;
        throw;
    };
#else
    std::cout << "Database stub: saveCreatorIdentity(" << identity.full_name << ")" << std::endl;
#endif
};

Database::CreatorIdentity Database::getCreatorIdentity() {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        CreatorIdentity identity{};
        auto result = session->sql("SELECT id, full_name, role, project, website, github, description, "
                                   "updated_by, created_at, updated_at "
                                   "FROM " + dbSchema + ".creator_identity ORDER BY id DESC LIMIT 1")
                       .execute();
        auto row = result.fetchOne();
        if (row) {
            identity.id = row[0].get<int>();
            identity.full_name = row[1].get<std::string>();
            identity.role = row[2].get<std::string>();
            identity.project = row[3].get<std::string>();
            identity.website = row[4].get<std::string>();
            identity.github = row[5].get<std::string>();
            identity.description = row[6].get<std::string>();
            identity.updated_by = row[7].get<std::string>();
            identity.created_at = row[8].get<std::string>();
            identity.updated_at = row[9].get<std::string>();
        }
        return identity;
    } catch (const std::exception& ex) {
        std::cerr << "Error getting creator identity: " << ex.what() << std::endl;
        throw;
    };
#else
    CreatorIdentity identity{};
    identity.full_name = "Carlon van Spijker";
    identity.role = "Creator and founder";
    identity.project = "CoreAI3D";
    identity.website = "https://coreai3d.nl";
    identity.github = "https://github.com/g0dpwn3r/CoreAI3D";
    identity.description = "Carlon van Spijker is the creator, founder and primary owner of CoreAI3D.";
    return identity;
#endif
};

Database::CreatorIdentity Database::getCreatorIdentityOrDefault(const CreatorIdentity& defaults) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        CreatorIdentity identity = getCreatorIdentity();
        if (identity.id == 0) {
            return defaults;
        }
        return identity;
    } catch (const std::exception& ex) {
        std::cerr << "Error getting creator identity, using defaults: " << ex.what() << std::endl;
        return defaults;
    };
#else
    return defaults;
#endif
};

// ===================================================================
// PHASE 2: User Memory Methods
// ===================================================================
long long Database::saveUserMemory(const UserMemory& memory) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        if (memory.id > 0) {
            // Update existing
            session->sql("UPDATE " + dbSchema + ".user_memories SET "
                         "category = ?, key_name = ?, content = ?, embedding = ?, metadata = ?, "
                         "source_conversation_id = ?, confidence = ?, verified = ?, is_active = ?, "
                         "updated_at = CURRENT_TIMESTAMP "
                         "WHERE id = ? AND user_id = ?")
                    .bind(memory.category)
                    .bind(memory.key_name)
                    .bind(memory.content)
                    .bind(memory.embedding.dump())
                    .bind(memory.metadata)
                    .bind(memory.source_conversation_id)
                    .bind(memory.confidence)
                    .bind(memory.verified)
                    .bind(memory.is_active)
                    .bind(memory.id)
                    .bind(memory.user_id)
                    .execute();
            return memory.id;
        } else {
            // Insert new
            auto result = session->sql("INSERT INTO " + dbSchema + ".user_memories "
                         "(user_id, category, key_name, content, embedding, metadata, "
                         "source_conversation_id, confidence, verified, is_active) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
                    .bind(memory.user_id)
                    .bind(memory.category)
                    .bind(memory.key_name)
                    .bind(memory.content)
                    .bind(memory.embedding.dump())
                    .bind(memory.metadata)
                    .bind(memory.source_conversation_id)
                    .bind(memory.confidence)
                    .bind(memory.verified)
                    .bind(memory.is_active)
                    .execute();
            auto id = result.getAutoIncrementValue();
            return static_cast<long long>(id);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error saving user memory: " << ex.what() << std::endl;
        throw;
    };
#else
    std::cout << "Database stub: saveUserMemory(" << memory.user_id << ")" << std::endl;
    return 1;
#endif
};

std::vector<Database::UserMemory> Database::getUserMemories(const std::string& userId, const std::string& category, int limit) {
    std::vector<UserMemory> memories;
    ensureConnection();
#ifdef USE_MYSQL
    try {
        std::string query = "SELECT id, user_id, category, key_name, content, embedding, metadata, "
                           "source_conversation_id, confidence, verified, is_active, created_at, updated_at "
                           "FROM " + dbSchema + ".user_memories "
                           "WHERE user_id = ? AND is_active = 1";
        if (!category.empty()) {
            query += " AND category = ?";
        }
        query += " ORDER BY created_at DESC LIMIT ?";
        
        auto stmt = session->sql(query).bind(userId);
        if (!category.empty()) {
            stmt.bind(category);
        }
        stmt.bind(limit);
        
        auto result = stmt.execute();
        for (auto row : result) {
            UserMemory mem;
            mem.id = row[0].get<int64_t>();
            mem.user_id = row[1].get<std::string>();
            mem.category = row[2].get<std::string>();
            mem.key_name = row[3].get<std::string>();
            mem.content = row[4].get<std::string>();
            try { mem.embedding = nlohmann::json::parse(row[5].get<std::string>()); } catch (...) { mem.embedding = nlohmann::json::array(); }
            mem.metadata = row[6].get<std::string>();
            mem.source_conversation_id = row[7].get<int64_t>();
            mem.confidence = row[8].get<float>();
            mem.verified = row[9].get<int>();
            mem.is_active = row[10].get<int>();
            mem.created_at = row[11].get<std::string>();
            mem.updated_at = row[12].get<std::string>();
            memories.push_back(mem);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error getting user memories: " << ex.what() << std::endl;
    };
#else
    // Stub
#endif
    return memories;
};

std::vector<Database::UserMemory> Database::searchUserMemories(const std::string& userId, const std::string& query, int limit) {
    // For semantic search, we'd use embeddings. For now, simple text search.
    std::vector<UserMemory> memories;
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT id, user_id, category, key_name, content, embedding, metadata, "
                                   "source_conversation_id, confidence, verified, is_active, created_at, updated_at "
                                   "FROM " + dbSchema + ".user_memories "
                                   "WHERE user_id = ? AND is_active = 1 AND "
                                   "(content LIKE ? OR key_name LIKE ?) "
                                   "ORDER BY created_at DESC LIMIT ?")
                       .bind(userId)
                       .bind("%" + query + "%")
                       .bind("%" + query + "%")
                       .bind(limit)
                       .execute();
        for (auto row : result) {
            UserMemory mem;
            mem.id = row[0].get<int64_t>();
            mem.user_id = row[1].get<std::string>();
            mem.category = row[2].get<std::string>();
            mem.key_name = row[3].get<std::string>();
            mem.content = row[4].get<std::string>();
            try { mem.embedding = nlohmann::json::parse(row[5].get<std::string>()); } catch (...) { mem.embedding = nlohmann::json::array(); }
            mem.metadata = row[6].get<std::string>();
            mem.source_conversation_id = row[7].get<int64_t>();
            mem.confidence = row[8].get<float>();
            mem.verified = row[9].get<int>();
            mem.is_active = row[10].get<int>();
            mem.created_at = row[11].get<std::string>();
            mem.updated_at = row[12].get<std::string>();
            memories.push_back(mem);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error searching user memories: " << ex.what() << std::endl;
    };
#else
    // Stub
#endif
    return memories;
};

Database::UserMemory Database::getUserMemory(long long id, const std::string& userId) {
    UserMemory mem{};
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT id, user_id, category, key_name, content, embedding, metadata, "
                                   "source_conversation_id, confidence, verified, is_active, created_at, updated_at "
                                   "FROM " + dbSchema + ".user_memories "
                                   "WHERE id = ? AND user_id = ?")
                       .bind(id)
                       .bind(userId)
                       .execute();
        auto row = result.fetchOne();
        if (row) {
            mem.id = row[0].get<int64_t>();
            mem.user_id = row[1].get<std::string>();
            mem.category = row[2].get<std::string>();
            mem.key_name = row[3].get<std::string>();
            mem.content = row[4].get<std::string>();
            try { mem.embedding = nlohmann::json::parse(row[5].get<std::string>()); } catch (...) { mem.embedding = nlohmann::json::array(); }
            mem.metadata = row[6].get<std::string>();
            mem.source_conversation_id = row[7].get<int64_t>();
            mem.confidence = row[8].get<float>();
            mem.verified = row[9].get<int>();
            mem.is_active = row[10].get<int>();
            mem.created_at = row[11].get<std::string>();
            mem.updated_at = row[12].get<std::string>();
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error getting user memory: " << ex.what() << std::endl;
    };
#endif
    return mem;
};

bool Database::deactivateUserMemory(long long id, const std::string& userId) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("UPDATE " + dbSchema + ".user_memories SET is_active = 0, updated_at = CURRENT_TIMESTAMP "
                                   "WHERE id = ? AND user_id = ?")
                       .bind(id)
                       .bind(userId)
                       .execute();
        return result.getAffectedItemsCount() > 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error deactivating user memory: " << ex.what() << std::endl;
        return false;
    };
#endif
    return false;
};

bool Database::deleteUserMemory(long long id, const std::string& userId) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("DELETE FROM " + dbSchema + ".user_memories WHERE id = ? AND user_id = ?")
                       .bind(id)
                       .bind(userId)
                       .execute();
        return result.getAffectedItemsCount() > 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error deleting user memory: " << ex.what() << std::endl;
        return false;
    };
#endif
    return false;
};

int Database::countUserMemories(const std::string& userId) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT COUNT(*) FROM " + dbSchema + ".user_memories WHERE user_id = ? AND is_active = 1")
                       .bind(userId)
                       .execute();
        auto row = result.fetchOne();
        if (row) return row[0].get<int>();
    } catch (const std::exception& ex) {
        std::cerr << "Error counting user memories: " << ex.what() << std::endl;
    };
#endif
    return 0;
};

// ===================================================================
// PHASE 4: Knowledge Base Methods
// ===================================================================
long long Database::saveKnowledgeEntry(const KnowledgeEntry& entry) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        if (entry.id > 0) {
            session->sql("UPDATE " + dbSchema + ".knowledge_base SET "
                         "topic = ?, content = ?, source_url = ?, source_type = ?, verified = ?, "
                         "retrieval_count = ?, last_verified_at = ?, embedding = ?, metadata = ?, "
                         "updated_at = CURRENT_TIMESTAMP "
                         "WHERE id = ?")
                    .bind(entry.topic)
                    .bind(entry.content)
                    .bind(entry.source_url)
                    .bind(entry.source_type)
                    .bind(entry.verified)
                    .bind(entry.retrieval_count)
                    .bind(entry.last_verified_at)
                    .bind(entry.embedding.dump())
                    .bind(entry.metadata)
                    .bind(entry.id)
                    .execute();
            return entry.id;
        } else {
            auto result = session->sql("INSERT INTO " + dbSchema + ".knowledge_base "
                         "(topic, content, source_url, source_type, verified, retrieval_count, "
                         "last_verified_at, embedding, metadata) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)")
                    .bind(entry.topic)
                    .bind(entry.content)
                    .bind(entry.source_url)
                    .bind(entry.source_type)
                    .bind(entry.verified)
                    .bind(entry.retrieval_count)
                    .bind(entry.last_verified_at)
                    .bind(entry.embedding.dump())
                    .bind(entry.metadata)
                    .execute();
            return static_cast<long long>(result.getAutoIncrementValue());
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error saving knowledge entry: " << ex.what() << std::endl;
        throw;
    };
#else
    return 1;
#endif
};

std::vector<Database::KnowledgeEntry> Database::searchKnowledge(const std::string& query, int limit) {
    std::vector<KnowledgeEntry> entries;
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT id, topic, content, source_url, source_type, verified, "
                                   "retrieval_count, last_verified_at, embedding, metadata, created_at, updated_at "
                                   "FROM " + dbSchema + ".knowledge_base "
                                   "WHERE verified = 1 AND (topic LIKE ? OR content LIKE ?) "
                                   "ORDER BY retrieval_count DESC, created_at DESC LIMIT ?")
                       .bind("%" + query + "%")
                       .bind("%" + query + "%")
                       .bind(limit)
                       .execute();
        for (auto row : result) {
            KnowledgeEntry e;
            e.id = row[0].get<int64_t>();
            e.topic = row[1].get<std::string>();
            e.content = row[2].get<std::string>();
            e.source_url = row[3].get<std::string>();
            e.source_type = row[4].get<std::string>();
            e.verified = row[5].get<int>();
            e.retrieval_count = row[6].get<int>();
            e.last_verified_at = row[7].get<std::string>();
            try { e.embedding = nlohmann::json::parse(row[8].get<std::string>()); } catch (...) { e.embedding = nlohmann::json::array(); }
            e.metadata = row[9].get<std::string>();
            e.created_at = row[10].get<std::string>();
            e.updated_at = row[11].get<std::string>();
            entries.push_back(e);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error searching knowledge: " << ex.what() << std::endl;
    };
#endif
    return entries;
};

std::vector<Database::KnowledgeEntry> Database::getKnowledgeByTopic(const std::string& topic, int limit) {
    std::vector<KnowledgeEntry> entries;
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT id, topic, content, source_url, source_type, verified, "
                                   "retrieval_count, last_verified_at, embedding, metadata, created_at, updated_at "
                                   "FROM " + dbSchema + ".knowledge_base "
                                   "WHERE topic = ? AND verified = 1 "
                                   "ORDER BY created_at DESC LIMIT ?")
                       .bind(topic)
                       .bind(limit)
                       .execute();
        for (auto row : result) {
            KnowledgeEntry e;
            e.id = row[0].get<int64_t>();
            e.topic = row[1].get<std::string>();
            e.content = row[2].get<std::string>();
            e.source_url = row[3].get<std::string>();
            e.source_type = row[4].get<std::string>();
            e.verified = row[5].get<int>();
            e.retrieval_count = row[6].get<int>();
            e.last_verified_at = row[7].get<std::string>();
            try { e.embedding = nlohmann::json::parse(row[8].get<std::string>()); } catch (...) { e.embedding = nlohmann::json::array(); }
            e.metadata = row[9].get<std::string>();
            e.created_at = row[10].get<std::string>();
            e.updated_at = row[11].get<std::string>();
            entries.push_back(e);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error getting knowledge by topic: " << ex.what() << std::endl;
    };
#endif
    return entries;
};

bool Database::verifyKnowledge(long long id) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("UPDATE " + dbSchema + ".knowledge_base SET verified = 1, last_verified_at = CURRENT_TIMESTAMP "
                                   "WHERE id = ?")
                       .bind(id)
                       .execute();
        return result.getAffectedItemsCount() > 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error verifying knowledge: " << ex.what() << std::endl;
        return false;
    };
#endif
    return false;
};

void Database::incrementKnowledgeRetrieval(long long id) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("UPDATE " + dbSchema + ".knowledge_base SET retrieval_count = retrieval_count + 1 WHERE id = ?")
               .bind(id)
               .execute();
    } catch (const std::exception& ex) {
        std::cerr << "Error incrementing knowledge retrieval: " << ex.what() << std::endl;
    };
#endif
};

// ===================================================================
// PHASE 8: Answer Feedback Methods
// ===================================================================
long long Database::saveAnswerFeedback(const AnswerFeedback& feedback) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("INSERT INTO " + dbSchema + ".answer_feedback "
                         "(user_id, conversation_id, message_id, rating, comment, answer_snapshot) "
                         "VALUES (?, ?, ?, ?, ?, ?)")
                    .bind(feedback.user_id)
                    .bind(feedback.conversation_id)
                    .bind(feedback.message_id)
                    .bind(feedback.rating)
                    .bind(feedback.comment)
                    .bind(feedback.answer_snapshot)
                    .execute();
        return static_cast<long long>(result.getAutoIncrementValue());
    } catch (const std::exception& ex) {
        std::cerr << "Error saving answer feedback: " << ex.what() << std::endl;
        throw;
    };
#else
    return 1;
#endif
};

std::vector<Database::AnswerFeedback> Database::getFeedbackForConversation(long long conversationId) {
    std::vector<AnswerFeedback> feedbacks;
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT id, user_id, conversation_id, message_id, rating, comment, answer_snapshot, created_at "
                                   "FROM " + dbSchema + ".answer_feedback "
                                   "WHERE conversation_id = ? ORDER BY created_at DESC")
                       .bind(conversationId)
                       .execute();
        for (auto row : result) {
            AnswerFeedback f;
            f.id = row[0].get<int64_t>();
            f.user_id = row[1].get<std::string>();
            f.conversation_id = row[2].get<int64_t>();
            f.message_id = row[3].get<int64_t>();
            f.rating = row[4].get<std::string>();
            f.comment = row[5].get<std::string>();
            f.answer_snapshot = row[6].get<std::string>();
            f.created_at = row[7].get<std::string>();
            feedbacks.push_back(f);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error getting feedback: " << ex.what() << std::endl;
    };
#endif
    return feedbacks;
};

// ===================================================================
// PHASE 7: Project Index Methods
// ===================================================================
void Database::upsertProjectIndex(const ProjectIndexEntry& entry) {
    ensureConnection();
#ifdef USE_MYSQL
    try {
        session->sql("INSERT INTO " + dbSchema + ".project_index "
                     "(file_path, file_type, language, summary, symbols, dependencies, content_hash) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?) "
                     "ON DUPLICATE KEY UPDATE "
                     "file_type = VALUES(file_type), "
                     "language = VALUES(language), "
                     "summary = VALUES(summary), "
                     "symbols = VALUES(symbols), "
                     "dependencies = VALUES(dependencies), "
                     "last_indexed = CURRENT_TIMESTAMP, "
                     "content_hash = VALUES(content_hash)")
                .bind(entry.file_path)
                .bind(entry.file_type)
                .bind(entry.language)
                .bind(entry.summary)
                .bind(entry.symbols.dump())
                .bind(entry.dependencies.dump())
                .bind(entry.content_hash)
                .execute();
    } catch (const std::exception& ex) {
        std::cerr << "Error upserting project index: " << ex.what() << std::endl;
    };
#endif
};

std::vector<Database::ProjectIndexEntry> Database::searchProjectIndex(const std::string& query, int limit) {
    std::vector<ProjectIndexEntry> entries;
    ensureConnection();
#ifdef USE_MYSQL
    try {
        auto result = session->sql("SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash "
                                   "FROM " + dbSchema + ".project_index "
                                   "WHERE file_path LIKE ? OR summary LIKE ? "
                                   "ORDER BY last_indexed DESC LIMIT ?")
                       .bind("%" + query + "%")
                       .bind("%" + query + "%")
                       .bind(limit)
                       .execute();
        for (auto row : result) {
            ProjectIndexEntry e;
            e.id = row[0].get<int64_t>();
            e.file_path = row[1].get<std::string>();
            e.file_type = row[2].get<std::string>();
            e.language = row[3].get<std::string>();
            e.summary = row[4].get<std::string>();
            try { e.symbols = nlohmann::json::parse(row[5].get<std::string>()); } catch (...) { e.symbols = nlohmann::json::array(); }
            try { e.dependencies = nlohmann::json::parse(row[6].get<std::string>()); } catch (...) { e.dependencies = nlohmann::json::array(); }
            e.last_indexed = row[7].get<std::string>();
            e.content_hash = row[8].get<std::string>();
            entries.push_back(e);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error searching project index: " << ex.what() << std::endl;
    };
#endif
    return entries;
};

std::vector<Database::ProjectIndexEntry> Database::getProjectFiles(const std::string& language) {
    std::vector<ProjectIndexEntry> entries;
    ensureConnection();
#ifdef USE_MYSQL
    try {
        std::string query = "SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash "
                           "FROM " + dbSchema + ".project_index";
        if (!language.empty()) {
            query += " WHERE language = ?";
        }
        query += " ORDER BY file_path";
        
        auto stmt = session->sql(query);
        if (!language.empty()) {
            stmt.bind(language);
        }
        
        auto result = stmt.execute();
        for (auto row : result) {
            ProjectIndexEntry e;
            e.id = row[0].get<int64_t>();
            e.file_path = row[1].get<std::string>();
            e.file_type = row[2].get<std::string>();
            e.language = row[3].get<std::string>();
            e.summary = row[4].get<std::string>();
            try { e.symbols = nlohmann::json::parse(row[5].get<std::string>()); } catch (...) { e.symbols = nlohmann::json::array(); }
            try { e.dependencies = nlohmann::json::parse(row[6].get<std::string>()); } catch (...) { e.dependencies = nlohmann::json::array(); }
            e.last_indexed = row[7].get<std::string>();
            e.content_hash = row[8].get<std::string>();
            entries.push_back(e);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error getting project files: " << ex.what() << std::endl;
    };
#endif
    return entries;
};

// Destructor for proper cleanup
Database::~Database() {
#ifdef USE_MYSQL
    if (session) {
        session->close();
        session.reset();
    };
#endif
};
