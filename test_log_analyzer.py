import os
import re
import tempfile
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch, MagicMock, call

import pytest
import pandas as pd

from parse_logs import (
    NginxLogParser,
    ParseStats,
    MAX_LINE_LENGTH,
    MAX_URI_LENGTH,
)
from analyze import LogAnalyzer
from report import (
    get_smtp_password,
    calculate_retry_delay,
    retry_with_exponential_backoff,
    DEFAULT_SMTP_TIMEOUT,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_DELAY_BASE,
    DEFAULT_RETRY_DELAY_MAX,
    SMTP_RETRYABLE_EXCEPTIONS,
)


SAMPLE_VALID_LOG_LINE = (
    '192.168.1.100 - user123 [02/May/2026:14:30:45 +0800] '
    '"GET /api/v1/users HTTP/1.1" 200 1234 '
    '"https://example.com/referer" '
    '"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36" '
    '0.1234'
)


SAMPLE_VALID_LOG_LINE2 = (
    '10.0.0.5 - - [02/May/2026:15:00:00 +0800] '
    '"POST /api/login HTTP/1.1" 404 567 '
    '"-" "curl/7.68.0" '
    '0.0567'
)


SAMPLE_VALID_LOG_LINE3 = (
    '192.168.1.200 - admin [02/May/2026:16:45:30 +0800] '
    '"PUT /api/config HTTP/2.0" 500 9999 '
    '"https://dashboard.example.com" '
    '"PostmanRuntime/7.29.0" '
    '2.5000'
)


def create_temp_log_file(lines: list) -> str:
    fd, path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    with open(path, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + '\n')
    return path


class TestParseLogsRegexSafety:
    def test_valid_log_line_parses_correctly(self):
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(SAMPLE_VALID_LOG_LINE)
        
        assert result is not None
        assert result['remote_addr'] == '192.168.1.100'
        assert result['remote_user'] == 'user123'
        assert result['request_method'] == 'GET'
        assert result['request_uri'] == '/api/v1/users'
        assert result['server_protocol'] == 'HTTP/1.1'
        assert result['status'] == 200
        assert result['body_bytes_sent'] == 1234
        assert result['request_time'] == 0.1234
        assert result['http_referer'] == 'https://example.com/referer'
        assert 'Mozilla' in result['http_user_agent']
        assert isinstance(result['time_local'], datetime)

    def test_ipv6_address_parsing(self):
        ipv6_line = (
            '2001:0db8:85a3:0000:0000:8a2e:0370:7334 - - [02/May/2026:14:30:45 +0800] '
            '"GET /test HTTP/1.1" 200 100 "-" "test" 0.1'
        )
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(ipv6_line)
        
        assert result is not None
        assert result['remote_addr'] == '2001:0db8:85a3:0000:0000:8a2e:0370:7334'

    def test_invalid_method_rejected(self):
        invalid_line = (
            '192.168.1.1 - - [02/May/2026:14:30:45 +0800] '
            '"get /test HTTP/1.1" 200 100 "-" "test" 0.1'
        )
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(invalid_line)
        
        assert result is None, "小写方法名应该被拒绝"

    def test_invalid_protocol_rejected(self):
        invalid_line = (
            '192.168.1.1 - - [02/May/2026:14:30:45 +0800] '
            '"GET /test FTP/1.0" 200 100 "-" "test" 0.1'
        )
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(invalid_line)
        
        assert result is None, "无效协议应该被拒绝"

    def test_invalid_status_code_rejected(self):
        invalid_line = (
            '192.168.1.1 - - [02/May/2026:14:30:45 +0800] '
            '"GET /test HTTP/1.1" 099 100 "-" "test" 0.1'
        )
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(invalid_line)
        
        assert result is None, "无效状态码应该被拒绝"

    def test_invalid_response_time_rejected(self):
        invalid_line = (
            '192.168.1.1 - - [02/May/2026:14:30:45 +0800] '
            '"GET /test HTTP/1.1" 200 100 "-" "test" abc'
        )
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(invalid_line)
        
        assert result is None, "非数字响应时间应该被拒绝"

    def test_multiple_dots_in_response_time_rejected(self):
        invalid_line = (
            '192.168.1.1 - - [02/May/2026:14:30:45 +0800] '
            '"GET /test HTTP/1.1" 200 100 "-" "test" 0.1.2'
        )
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(invalid_line)
        
        assert result is None, "多个小数点的响应时间应该被拒绝"

    def test_uri_too_long_rejected(self):
        long_uri = 'x' * (MAX_URI_LENGTH + 100)
        invalid_line = (
            f'192.168.1.1 - - [02/May/2026:14:30:45 +0800] '
            f'"GET /{long_uri} HTTP/1.1" 200 100 "-" "test" 0.1'
        )
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(invalid_line)
        
        assert result is None, "超长 URI 应该被拒绝"

    def test_line_too_long_rejected(self):
        parser = NginxLogParser("dummy.log")
        
        long_line = 'x' * (MAX_LINE_LENGTH + 100)
        result = parser.parse_line(long_line)
        
        assert result is None, "超长行应该被快速拒绝"

    def test_fullmatch_ensures_complete_match(self):
        extra_content_line = SAMPLE_VALID_LOG_LINE + ' EXTRA_CONTENT_SHOULD_NOT_BE_HERE'
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(extra_content_line)
        
        assert result is None, "尾部有多余内容的行应该被拒绝"


class TestParseAllWithStats:
    def test_parse_all_with_stats_basic(self):
        lines = [SAMPLE_VALID_LOG_LINE, SAMPLE_VALID_LOG_LINE2]
        log_file = create_temp_log_file(lines)
        
        try:
            parser = NginxLogParser(log_file)
            logs, stats = parser.parse_all_with_stats()
            
            assert stats.total_lines == 2
            assert stats.success_count == 2
            assert stats.fail_count == 0
            assert len(logs) == 2
        finally:
            os.unlink(log_file)

    def test_parse_all_with_stats_mixed_valid_invalid(self):
        lines = [
            SAMPLE_VALID_LOG_LINE,
            'INVALID LINE FORMAT',
            SAMPLE_VALID_LOG_LINE2,
            'ANOTHER BAD LINE',
        ]
        log_file = create_temp_log_file(lines)
        
        try:
            parser = NginxLogParser(log_file)
            logs, stats = parser.parse_all_with_stats()
            
            assert stats.total_lines == 4
            assert stats.success_count == 2
            assert stats.fail_count == 2
            assert len(stats.failed_samples) == 2
        finally:
            os.unlink(log_file)

    def test_parse_stream_yields_individual_records(self):
        lines = [SAMPLE_VALID_LOG_LINE, SAMPLE_VALID_LOG_LINE2]
        log_file = create_temp_log_file(lines)
        
        try:
            parser = NginxLogParser(log_file)
            records = list(parser.parse_stream())
            
            assert len(records) == 2
            assert records[0]['status'] == 200
            assert records[1]['status'] == 404
        finally:
            os.unlink(log_file)


class TestPercentileKeyFix:
    def test_format_percentile_key_integers(self):
        analyzer = LogAnalyzer()
        
        assert analyzer._format_percentile_key(0.5) == 'P50'
        assert analyzer._format_percentile_key(0.75) == 'P75'
        assert analyzer._format_percentile_key(0.9) == 'P90'
        assert analyzer._format_percentile_key(0.95) == 'P95'
        assert analyzer._format_percentile_key(0.99) == 'P99'

    def test_format_percentile_key_decimals(self):
        analyzer = LogAnalyzer()
        
        assert analyzer._format_percentile_key(0.999) == 'P99.9'
        assert analyzer._format_percentile_key(0.9999) == 'P99.99'
        assert analyzer._format_percentile_key(0.995) == 'P99.5'

    def test_format_percentile_key_removes_trailing_zeros(self):
        analyzer = LogAnalyzer()
        
        assert analyzer._format_percentile_key(0.990) == 'P99'
        assert analyzer._format_percentile_key(0.9900) == 'P99'
        assert analyzer._format_percentile_key(0.9990) == 'P99.9'

    def test_calculate_latency_percentiles_keys_correct(self):
        data = [
            {'request_time': 0.1, 'time_local': datetime.now()},
            {'request_time': 0.2, 'time_local': datetime.now()},
            {'request_time': 0.3, 'time_local': datetime.now()},
            {'request_time': 0.4, 'time_local': datetime.now()},
            {'request_time': 0.5, 'time_local': datetime.now()},
            {'request_time': 0.6, 'time_local': datetime.now()},
            {'request_time': 0.7, 'time_local': datetime.now()},
            {'request_time': 0.8, 'time_local': datetime.now()},
            {'request_time': 0.9, 'time_local': datetime.now()},
            {'request_time': 1.0, 'time_local': datetime.now()},
        ]
        
        analyzer = LogAnalyzer(data)
        percentiles = [0.5, 0.9, 0.99, 0.999]
        result = analyzer.calculate_latency_percentiles(percentiles)
        
        assert 'P50' in result
        assert 'P90' in result
        assert 'P99' in result
        assert 'P99.9' in result

    def test_report_key_compatibility(self):
        data = [
            {'request_time': i * 0.1, 'time_local': datetime.now()}
            for i in range(1, 101)
        ]
        
        analyzer = LogAnalyzer(data)
        result = analyzer.calculate_latency_percentiles()
        
        report_expected_keys = ['min', 'avg', 'P50', 'P75', 'P90', 'P95', 'P99', 'P99.9', 'max']
        for key in report_expected_keys:
            if key in ['min', 'avg', 'max', 'count']:
                continue
            if key == 'P99.9':
                assert 'P99.9' in result, f"键名 {key} 应该存在于结果中"
            else:
                assert key in result, f"键名 {key} 应该存在于结果中"


class TestAnalyzeBasic:
    def test_calculate_error_rate_basic(self):
        data = [
            {'status': 200, 'request_time': 0.1, 'time_local': datetime.now()},
            {'status': 201, 'request_time': 0.2, 'time_local': datetime.now()},
            {'status': 404, 'request_time': 0.3, 'time_local': datetime.now()},
            {'status': 500, 'request_time': 0.4, 'time_local': datetime.now()},
        ]
        
        analyzer = LogAnalyzer(data)
        error_stats = analyzer.calculate_error_rate()
        
        assert error_stats['total_requests'] == 4
        assert error_stats['error_requests'] == 2
        assert error_stats['client_errors'] == 1
        assert error_stats['server_errors'] == 1
        assert error_stats['error_rate'] == 0.5
        assert error_stats['client_error_rate'] == 0.25
        assert error_stats['server_error_rate'] == 0.25

    def test_get_hourly_trends(self):
        now = datetime.now()
        data = [
            {'status': 200, 'request_time': 0.1, 'time_local': now.replace(hour=10)},
            {'status': 404, 'request_time': 0.2, 'time_local': now.replace(hour=10)},
            {'status': 200, 'request_time': 0.3, 'time_local': now.replace(hour=11)},
            {'status': 500, 'request_time': 0.4, 'time_local': now.replace(hour=11)},
            {'status': 200, 'request_time': 0.5, 'time_local': now.replace(hour=11)},
        ]
        
        analyzer = LogAnalyzer(data)
        trends = analyzer.get_hourly_trends()
        
        assert len(trends) == 2
        
        hour_10 = trends[trends['hour'] == 10].iloc[0]
        assert hour_10['requests'] == 2
        assert hour_10['errors'] == 1
        
        hour_11 = trends[trends['hour'] == 11].iloc[0]
        assert hour_11['requests'] == 3
        assert hour_11['errors'] == 1

    def test_empty_dataframe_returns_empty_results(self):
        analyzer = LogAnalyzer([])
        
        error_stats = analyzer.calculate_error_rate()
        assert error_stats['total_requests'] == 0
        assert error_stats['error_rate'] == 0.0
        
        latency_stats = analyzer.calculate_latency_percentiles()
        assert latency_stats == {}
        
        status_dist = analyzer.get_status_distribution()
        assert status_dist == {}
        
        trends = analyzer.get_hourly_trends()
        assert trends.empty


class TestEmailRetryMechanism:
    def test_calculate_retry_delay_exponential(self):
        assert calculate_retry_delay(0) == DEFAULT_RETRY_DELAY_BASE
        assert calculate_retry_delay(1) == DEFAULT_RETRY_DELAY_BASE * 2
        assert calculate_retry_delay(2) == DEFAULT_RETRY_DELAY_BASE * 4

    def test_calculate_retry_delay_max_limit(self):
        base = 2
        max_delay = 10
        
        delay = calculate_retry_delay(10, base, max_delay)
        assert delay == max_delay

    def test_retry_with_exponential_backoff_success_on_first(self):
        mock_func = MagicMock(return_value='success')
        
        result = retry_with_exponential_backoff(mock_func)
        
        assert result == 'success'
        assert mock_func.call_count == 1

    def test_retry_with_exponential_backoff_success_after_retries(self):
        call_count = [0]
        
        def flaky_func():
            call_count[0] += 1
            if call_count[0] < 3:
                raise ConnectionError("Temporary error")
            return 'success'
        
        result = retry_with_exponential_backoff(flaky_func, max_retries=3)
        
        assert result == 'success'
        assert call_count[0] == 3

    def test_retry_with_exponential_backoff_fails_after_max_retries(self):
        mock_func = MagicMock(side_effect=ConnectionError("Permanent error"))
        
        with pytest.raises(ConnectionError):
            retry_with_exponential_backoff(mock_func, max_retries=2)
        
        assert mock_func.call_count == 2

    def test_get_smtp_password_from_cli(self):
        result = get_smtp_password("cli_password_123")
        assert result == "cli_password_123"

    def test_get_smtp_password_from_env(self):
        with patch.dict(os.environ, {'SMTP_PASSWORD': 'env_password_456'}):
            result = get_smtp_password(None)
            assert result == 'env_password_456'

    def test_get_smtp_password_raises_when_none(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError) as exc_info:
                get_smtp_password(None)
            
            assert "未提供 SMTP 密码" in str(exc_info.value)


class TestReportGenerator:
    def test_generate_trend_charts_returns_empty_for_no_data(self):
        from report import ReportGenerator
        
        analyzer = LogAnalyzer([])
        reporter = ReportGenerator(analyzer)
        
        charts = reporter.generate_trend_charts(tempfile.gettempdir())
        assert charts == {}

    def test_generate_html_report_basic(self):
        from report import ReportGenerator
        
        now = datetime.now()
        data = [
            {'status': 200, 'request_time': 0.1, 'time_local': now.replace(hour=10)},
            {'status': 200, 'request_time': 0.2, 'time_local': now.replace(hour=10)},
            {'status': 404, 'request_time': 0.3, 'time_local': now.replace(hour=11)},
            {'status': 500, 'request_time': 0.5, 'time_local': now.replace(hour=12)},
        ]
        
        analyzer = LogAnalyzer(data)
        reporter = ReportGenerator(analyzer)
        
        report_data = analyzer.get_daily_report()
        html = reporter.generate_html_report({}, report_data)
        
        assert 'Nginx 服务器日志日报' in html
        assert '总请求数' in html
        assert '错误率' in html


class TestEdgeCases:
    def test_status_distribution(self):
        data = [
            {'status': 200, 'request_time': 0.1, 'time_local': datetime.now()},
            {'status': 200, 'request_time': 0.2, 'time_local': datetime.now()},
            {'status': 404, 'request_time': 0.3, 'time_local': datetime.now()},
            {'status': 500, 'request_time': 0.4, 'time_local': datetime.now()},
            {'status': 500, 'request_time': 0.5, 'time_local': datetime.now()},
        ]
        
        analyzer = LogAnalyzer(data)
        dist = analyzer.get_status_distribution()
        
        assert dist[200] == 2
        assert dist[404] == 1
        assert dist[500] == 2

    def test_get_response_time_stats(self):
        lines = [SAMPLE_VALID_LOG_LINE, SAMPLE_VALID_LOG_LINE2, SAMPLE_VALID_LOG_LINE3]
        log_file = create_temp_log_file(lines)
        
        try:
            parser = NginxLogParser(log_file)
            logs = parser.parse_all()
            stats = parser.get_response_time_stats(logs)
            
            assert stats['min'] == 0.0567
            assert stats['max'] == 2.5
            assert stats['count'] == 3
            assert 'avg' in stats
        finally:
            os.unlink(log_file)

    def test_get_status_distribution(self):
        lines = [SAMPLE_VALID_LOG_LINE, SAMPLE_VALID_LOG_LINE2, SAMPLE_VALID_LOG_LINE3]
        log_file = create_temp_log_file(lines)
        
        try:
            parser = NginxLogParser(log_file)
            logs = parser.parse_all()
            dist = parser.get_status_distribution(logs)
            
            assert dist[200] == 1
            assert dist[404] == 1
            assert dist[500] == 1
        finally:
            os.unlink(log_file)

    def test_file_not_found_raises(self):
        parser = NginxLogParser('/nonexistent/path/to/file.log')
        
        with pytest.raises(FileNotFoundError):
            parser.parse_all()

    def test_http2_protocol_supported(self):
        http2_line = (
            '192.168.1.1 - - [02/May/2026:14:30:45 +0800] '
            '"GET /test HTTP/2.0" 200 100 "-" "test" 0.1'
        )
        parser = NginxLogParser("dummy.log")
        result = parser.parse_line(http2_line)
        
        assert result is not None
        assert result['server_protocol'] == 'HTTP/2.0'
