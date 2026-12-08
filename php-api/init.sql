CREATE TABLE IF NOT EXISTS predictions (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    hours_studied DECIMAL(4, 1) NOT NULL,
    attendance_percentage DECIMAL(5, 1) NOT NULL,
    previous_score DECIMAL(5, 1) NOT NULL,
    sleep_hours DECIMAL(4, 1) NOT NULL,
    tutoring_sessions TINYINT UNSIGNED NOT NULL,
    parental_education ENUM('high_school', 'college', 'bachelor', 'graduate') NOT NULL,
    learning_resources ENUM('low', 'medium', 'high') NOT NULL,
    extracurricular_activities ENUM('no', 'yes') NOT NULL,
    predicted_score DECIMAL(5, 2) NOT NULL,
    model_name VARCHAR(100) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_predictions_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
