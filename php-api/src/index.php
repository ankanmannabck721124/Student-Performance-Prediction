<?php
declare(strict_types=1);

header('Content-Type: application/json; charset=utf-8');

function respond(int $status, array $body): never
{
    http_response_code($status);
    echo json_encode($body, JSON_THROW_ON_ERROR);
    exit;
}

function database(): PDO
{
    $host = getenv('DB_HOST') ?: 'mysql';
    $database = getenv('DB_NAME') ?: 'student_performance';
    $username = getenv('DB_USER') ?: 'student_app';
    $password = getenv('DB_PASSWORD') ?: 'local-dev-password';
    $dsn = sprintf(
        'mysql:host=%s;dbname=%s;charset=utf8mb4',
        $host,
        $database
    );

    return new PDO($dsn, $username, $password, [
        PDO::ATTR_ERRMODE => PDO::ERRMODE_EXCEPTION,
        PDO::ATTR_EMULATE_PREPARES => false,
        PDO::ATTR_DEFAULT_FETCH_MODE => PDO::FETCH_ASSOC,
    ]);
}

function validateStudent(array $student): array
{
    $ranges = [
        'hours_studied' => [0, 12],
        'attendance_percentage' => [60, 100],
        'previous_score' => [35, 100],
        'sleep_hours' => [3.5, 10],
        'tutoring_sessions' => [0, 8],
    ];
    $clean = [];

    foreach ($ranges as $field => [$minimum, $maximum]) {
        $value = $student[$field] ?? null;
        if (!is_numeric($value) || !is_finite((float) $value)) {
            respond(422, ['error' => "Student field '$field' must be a finite number."]);
        }

        $number = (float) $value;
        if ($number < $minimum || $number > $maximum) {
            respond(422, ['error' => "Student field '$field' is outside the allowed range."]);
        }
        if ($field === 'tutoring_sessions' && floor($number) !== $number) {
            respond(422, ['error' => "Student field '$field' must be an integer."]);
        }
        $clean[$field] = $number;
    }

    $allowed = [
        'parental_education' => ['high_school', 'college', 'bachelor', 'graduate'],
        'learning_resources' => ['low', 'medium', 'high'],
        'extracurricular_activities' => ['no', 'yes'],
    ];
    foreach ($allowed as $field => $choices) {
        $value = $student[$field] ?? null;
        if (!is_string($value) || !in_array($value, $choices, true)) {
            respond(422, ['error' => "Student field '$field' has an invalid value."]);
        }
        $clean[$field] = $value;
    }

    return $clean;
}

$path = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH);
$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';

if ($path === '/health' && $method === 'GET') {
    try {
        database()->query('SELECT 1');
        respond(200, ['status' => 'ok', 'database' => 'connected']);
    } catch (Throwable $exception) {
        error_log($exception->getMessage());
        respond(503, ['status' => 'error', 'database' => 'unavailable']);
    }
}

if ($path !== '/predictions') {
    respond(404, ['error' => 'Endpoint not found.']);
}

try {
    $pdo = database();

    if ($method === 'POST') {
        $body = json_decode(file_get_contents('php://input') ?: '', true);
        if (!is_array($body) || !is_array($body['student'] ?? null)) {
            respond(400, ['error' => 'Request must include a student object.']);
        }

        $student = validateStudent($body['student']);
        $score = $body['final_score'] ?? null;
        if (!is_numeric($score) || !is_finite((float) $score) || $score < 0 || $score > 100) {
            respond(422, ['error' => 'final_score must be a number between 0 and 100.']);
        }
        $model = $body['model_name'] ?? null;
        if (!is_string($model) || trim($model) === '' || strlen($model) > 100) {
            respond(422, ['error' => 'model_name must be a non-empty string of at most 100 characters.']);
        }

        $statement = $pdo->prepare(
            'INSERT INTO predictions (
                hours_studied, attendance_percentage, previous_score, sleep_hours,
                tutoring_sessions, parental_education, learning_resources,
                extracurricular_activities, predicted_score, model_name
            ) VALUES (
                :hours_studied, :attendance_percentage, :previous_score, :sleep_hours,
                :tutoring_sessions, :parental_education, :learning_resources,
                :extracurricular_activities, :predicted_score, :model_name
            )'
        );
        $statement->execute([
            ...$student,
            'predicted_score' => (float) $score,
            'model_name' => trim($model),
        ]);

        respond(201, [
            'id' => (int) $pdo->lastInsertId(),
            'predicted_score' => (float) $score,
            'model_name' => trim($model),
        ]);
    }

    if ($method === 'GET') {
        $limit = filter_var($_GET['limit'] ?? '50', FILTER_VALIDATE_INT);
        if ($limit === false || $limit < 1 || $limit > 200) {
            respond(422, ['error' => 'limit must be an integer between 1 and 200.']);
        }

        $statement = $pdo->query(
            'SELECT id, hours_studied, attendance_percentage, previous_score,
                    sleep_hours, tutoring_sessions, parental_education,
                    learning_resources, extracurricular_activities,
                    predicted_score, model_name, created_at
             FROM predictions ORDER BY id DESC LIMIT ' . (int) $limit
        );
        respond(200, ['predictions' => $statement->fetchAll()]);
    }

    header('Allow: GET, POST');
    respond(405, ['error' => 'Method not allowed.']);
} catch (Throwable $exception) {
    error_log($exception->getMessage());
    respond(500, ['error' => 'Database request failed. Check the PHP API logs.']);
}
