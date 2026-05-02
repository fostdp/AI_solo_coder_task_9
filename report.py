import os
import json
import time
import smtplib
import logging
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable, Type, Tuple

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from analyze import LogAnalyzer


logger = logging.getLogger(__name__)

DEFAULT_SMTP_TIMEOUT = 30
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY_BASE = 2
DEFAULT_RETRY_DELAY_MAX = 10

SMTP_RETRYABLE_EXCEPTIONS = (
    smtplib.SMTPConnectError,
    smtplib.SMTPHeloError,
    smtplib.SMTPException,
    TimeoutError,
    ConnectionError,
    ConnectionResetError,
    OSError,
)


def get_smtp_password(cli_password: Optional[str] = None) -> str:
    if cli_password:
        return cli_password
    
    env_password = os.environ.get('SMTP_PASSWORD', '')
    if env_password:
        logger.info("从环境变量 SMTP_PASSWORD 读取密码")
        return env_password
    
    raise ValueError("未提供 SMTP 密码。请通过命令行参数 --password 或环境变量 SMTP_PASSWORD 提供")


def calculate_retry_delay(attempt: int, base: float = DEFAULT_RETRY_DELAY_BASE, max_delay: float = DEFAULT_RETRY_DELAY_MAX) -> float:
    delay = base * (2 ** attempt)
    return min(delay, max_delay)


def retry_with_exponential_backoff(
    func: Callable,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retryable_exceptions: Tuple[Type[Exception], ...] = SMTP_RETRYABLE_EXCEPTIONS,
    base_delay: float = DEFAULT_RETRY_DELAY_BASE,
    max_delay: float = DEFAULT_RETRY_DELAY_MAX,
) -> Any:
    last_exception = None
    
    for attempt in range(max_retries):
        try:
            return func()
        except retryable_exceptions as e:
            last_exception = e
            delay = calculate_retry_delay(attempt, base_delay, max_delay)
            logger.warning(
                f"尝试 {attempt + 1}/{max_retries} 失败，{delay:.1f} 秒后重试: {type(e).__name__}: {e}"
            )
            time.sleep(delay)
    
    logger.error(f"所有 {max_retries} 次尝试都失败了")
    raise last_exception or Exception("重试失败")


plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class ReportGenerator:
    def __init__(self, analyzer: LogAnalyzer = None):
        self.analyzer = analyzer
        self.report_data = {}

    def generate_trend_charts(self, output_dir: str = '.') -> Dict[str, str]:
        if self.analyzer is None or self.analyzer.df is None or self.analyzer.df.empty:
            return {}

        os.makedirs(output_dir, exist_ok=True)

        chart_paths = {}
        hourly_trends = self.analyzer.get_hourly_trends()

        if hourly_trends.empty:
            return chart_paths

        chart_paths['error_rate'] = self._plot_error_rate_trend(hourly_trends, output_dir)
        chart_paths['latency'] = self._plot_latency_trend(hourly_trends, output_dir)
        chart_paths['status_distribution'] = self._plot_status_distribution(output_dir)
        chart_paths['request_volume'] = self._plot_request_volume(hourly_trends, output_dir)

        return chart_paths

    def _plot_error_rate_trend(self, hourly_trends: pd.DataFrame, output_dir: str) -> str:
        fig, ax1 = plt.subplots(figsize=(12, 6))

        ax1.set_xlabel('时间 (小时)')
        ax1.set_ylabel('错误率 (%)', color='tab:red')
        ax1.plot(hourly_trends['hour'], hourly_trends['error_rate'] * 100, 
                 color='tab:red', marker='o', linewidth=2, label='错误率')
        ax1.tick_params(axis='y', labelcolor='tab:red')
        ax1.set_ylim(bottom=0)

        ax2 = ax1.twinx()
        ax2.set_ylabel('请求数', color='tab:blue')
        ax2.bar(hourly_trends['hour'], hourly_trends['requests'], 
                color='tab:blue', alpha=0.3, label='请求数')
        ax2.tick_params(axis='y', labelcolor='tab:blue')

        ax1.set_xticks(hourly_trends['hour'])
        ax1.set_xticklabels([f'{h:02d}:00' for h in hourly_trends['hour']], rotation=45)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

        plt.title('错误率与请求数趋势图', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = os.path.join(output_dir, 'error_rate_trend.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def _plot_latency_trend(self, hourly_trends: pd.DataFrame, output_dir: str) -> str:
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(hourly_trends['hour'], hourly_trends['avg_response_time'] * 1000, 
                color='tab:green', marker='s', linewidth=2, label='平均响应时间')
        ax.plot(hourly_trends['hour'], hourly_trends['p99_response_time'] * 1000, 
                color='tab:orange', marker='^', linewidth=2, label='P99响应时间')

        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('响应时间 (毫秒)')
        ax.set_title('响应时间趋势图', fontsize=14, fontweight='bold')

        ax.set_xticks(hourly_trends['hour'])
        ax.set_xticklabels([f'{h:02d}:00' for h in hourly_trends['hour']], rotation=45)

        ax.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = os.path.join(output_dir, 'latency_trend.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def _plot_status_distribution(self, output_dir: str) -> str:
        status_dist = self.analyzer.get_status_distribution()
        if not status_dist:
            return ''

        labels = []
        sizes = []
        colors = []

        for status, count in status_dist.items():
            labels.append(str(status))
            sizes.append(count)
            if 200 <= status < 300:
                colors.append('#2ECC71')
            elif 300 <= status < 400:
                colors.append('#3498DB')
            elif 400 <= status < 500:
                colors.append('#F39C12')
            elif 500 <= status < 600:
                colors.append('#E74C3C')
            else:
                colors.append('#95A5A6')

        fig, ax = plt.subplots(figsize=(10, 8))
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors,
            autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 10}
        )
        ax.set_title('HTTP状态码分布图', fontsize=14, fontweight='bold')
        plt.legend(wedges, labels, title="状态码", loc="best", bbox_to_anchor=(1, 0, 0.5, 1))

        output_path = os.path.join(output_dir, 'status_distribution.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def _plot_request_volume(self, hourly_trends: pd.DataFrame, output_dir: str) -> str:
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(hourly_trends['hour'], hourly_trends['requests'], 
               color='tab:blue', alpha=0.7, edgecolor='navy')

        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('请求数')
        ax.set_title('每小时请求量分布图', fontsize=14, fontweight='bold')

        ax.set_xticks(hourly_trends['hour'])
        ax.set_xticklabels([f'{h:02d}:00' for h in hourly_trends['hour']], rotation=45)

        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()

        output_path = os.path.join(output_dir, 'request_volume.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def generate_html_report(self, chart_paths: Dict[str, str], report_data: Dict[str, Any]) -> str:
        error_stats = report_data.get('error_statistics', {})
        latency_stats = report_data.get('latency_statistics', {})
        summary = report_data.get('summary', {})

        html = f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Nginx 日志日报 - {datetime.now().strftime('%Y-%m-%d')}</title>
            <style>
                body {{
                    font-family: 'Microsoft YaHei', 'SimHei', Arial, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background-color: #f5f7fa;
                }}
                .container {{
                    max-width: 1200px;
                    margin: 0 auto;
                    background-color: white;
                    padding: 30px;
                    border-radius: 8px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                h1 {{
                    color: #2c3e50;
                    text-align: center;
                    border-bottom: 3px solid #3498db;
                    padding-bottom: 15px;
                }}
                h2 {{
                    color: #34495e;
                    border-left: 4px solid #3498db;
                    padding-left: 12px;
                    margin-top: 30px;
                }}
                .summary-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 20px;
                    margin: 20px 0;
                }}
                .summary-card {{
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 20px;
                    border-radius: 8px;
                    text-align: center;
                }}
                .summary-card.warning {{
                    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                }}
                .summary-card.success {{
                    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                }}
                .summary-card.error {{
                    background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
                }}
                .summary-card .value {{
                    font-size: 32px;
                    font-weight: bold;
                    margin: 10px 0;
                }}
                .summary-card .label {{
                    font-size: 14px;
                    opacity: 0.9;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin: 20px 0;
                }}
                th, td {{
                    padding: 12px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }}
                th {{
                    background-color: #34495e;
                    color: white;
                }}
                tr:hover {{
                    background-color: #f5f5f5;
                }}
                .chart-container {{
                    margin: 20px 0;
                    text-align: center;
                }}
                .chart-container img {{
                    max-width: 100%;
                    height: auto;
                    border-radius: 8px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                }}
                .footer {{
                    text-align: center;
                    margin-top: 40px;
                    padding-top: 20px;
                    border-top: 1px solid #ddd;
                    color: #7f8c8d;
                    font-size: 12px;
                }}
                .status-badge {{
                    display: inline-block;
                    padding: 4px 10px;
                    border-radius: 20px;
                    font-size: 12px;
                    font-weight: bold;
                }}
                .status-ok {{ background-color: #d4edda; color: #155724; }}
                .status-warning {{ background-color: #fff3cd; color: #856404; }}
                .status-critical {{ background-color: #f8d7da; color: #721c24; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Nginx 服务器日志日报</h1>
                
                <div style="text-align: center; color: #7f8c8d; margin-bottom: 20px;">
                    报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    {"<br>数据时间范围: " + summary.get('data_start', 'N/A') + " ~ " + summary.get('data_end', 'N/A') if summary.get('data_start') else ""}
                </div>

                <h2>📈 核心指标概览</h2>
                <div class="summary-grid">
                    <div class="summary-card success">
                        <div class="value">{error_stats.get('total_requests', 0):,}</div>
                        <div class="label">总请求数</div>
                    </div>
                    <div class="summary-card {'error' if error_stats.get('error_rate', 0) > 0.05 else 'warning' if error_stats.get('error_rate', 0) > 0.01 else 'success'}">
                        <div class="value">{error_stats.get('error_rate', 0)*100:.2f}%</div>
                        <div class="label">错误率</div>
                    </div>
                    <div class="summary-card success">
                        <div class="value">{latency_stats.get('avg', 0)*1000:.2f}ms</div>
                        <div class="label">平均响应时间</div>
                    </div>
                    <div class="summary-card {'warning' if latency_stats.get('P99', 0) > 1 else 'success'}">
                        <div class="value">{latency_stats.get('P99', 0)*1000:.2f}ms</div>
                        <div class="label">P99响应时间</div>
                    </div>
                </div>

                <h2>📋 详细统计数据</h2>
                
                <h3>错误统计</h3>
                <table>
                    <thead>
                        <tr>
                            <th>指标</th>
                            <th>数值</th>
                            <th>状态</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>总请求数</td>
                            <td>{error_stats.get('total_requests', 0):,}</td>
                            <td><span class="status-badge status-ok">正常</span></td>
                        </tr>
                        <tr>
                            <td>错误请求数</td>
                            <td>{error_stats.get('error_requests', 0):,}</td>
                            <td>{'<span class="status-badge status-critical">警告</span>' if error_stats.get('error_requests', 0) > 100 else '<span class="status-badge status-ok">正常</span>'}</td>
                        </tr>
                        <tr>
                            <td>客户端错误 (4xx)</td>
                            <td>{error_stats.get('client_errors', 0):,} ({error_stats.get('client_error_rate', 0)*100:.2f}%)</td>
                            <td></td>
                        </tr>
                        <tr>
                            <td>服务器错误 (5xx)</td>
                            <td>{error_stats.get('server_errors', 0):,} ({error_stats.get('server_error_rate', 0)*100:.2f}%)</td>
                            <td>{'<span class="status-badge status-critical">严重</span>' if error_stats.get('server_error_rate', 0) > 0.01 else '<span class="status-badge status-ok">正常</span>'}</td>
                        </tr>
                    </tbody>
                </table>

                <h3>延迟统计</h3>
                <table>
                    <thead>
                        <tr>
                            <th>百分位</th>
                            <th>响应时间 (秒)</th>
                            <th>响应时间 (毫秒)</th>
                        </tr>
                    </thead>
                    <tbody>
        """

        for key in ['min', 'avg', 'P50', 'P75', 'P90', 'P95', 'P99', 'P99.9', 'max']:
            if key in latency_stats:
                val = latency_stats[key]
                html += f"""
                        <tr>
                            <td>{key}</td>
                            <td>{val:.4f}s</td>
                            <td>{val*1000:.2f}ms</td>
                        </tr>
                """

        html += """
                    </tbody>
                </table>

                <h2>📉 趋势图表</h2>
        """

        if chart_paths.get('error_rate'):
            html += f"""
                <div class="chart-container">
                    <h3>错误率与请求数趋势</h3>
                    <img src="cid:error_rate_trend" alt="错误率趋势图">
                </div>
            """

        if chart_paths.get('latency'):
            html += f"""
                <div class="chart-container">
                    <h3>响应时间趋势</h3>
                    <img src="cid:latency_trend" alt="响应时间趋势图">
                </div>
            """

        if chart_paths.get('status_distribution'):
            html += f"""
                <div class="chart-container">
                    <h3>状态码分布</h3>
                    <img src="cid:status_distribution" alt="状态码分布图">
                </div>
            """

        if chart_paths.get('request_volume'):
            html += f"""
                <div class="chart-container">
                    <h3>请求量分布</h3>
                    <img src="cid:request_volume" alt="请求量分布图">
                </div>
            """

        html += """
                <div class="footer">
                    <p>此报告由日志分析系统自动生成</p>
                    <p>© 2024 Server Log Analyzer</p>
                </div>
            </div>
        </body>
        </html>
        """

        return html

    def send_email(self, 
                   smtp_server: str,
                   smtp_port: int,
                   sender: str,
                   password: str,
                   recipients: List[str],
                   subject: str = None,
                   html_content: str = None,
                   chart_paths: Dict[str, str] = None,
                   attachments: List[str] = None,
                   timeout: float = DEFAULT_SMTP_TIMEOUT,
                   use_tls: bool = None,
                   use_ssl: bool = None) -> bool:
        
        if subject is None:
            subject = f"📊 Nginx 日志日报 - {datetime.now().strftime('%Y-%m-%d')}"

        if use_ssl is None:
            use_ssl = (smtp_port == 465)
        if use_tls is None:
            use_tls = (smtp_port == 587)

        msg = MIMEMultipart('related')
        msg['From'] = sender
        msg['To'] = ', '.join(recipients)
        msg['Subject'] = subject

        alternative = MIMEMultipart('alternative')
        msg.attach(alternative)

        if html_content:
            alternative.attach(MIMEText(html_content, 'html', 'utf-8'))

        if chart_paths:
            cid_mapping = {
                'error_rate': 'error_rate_trend',
                'latency': 'latency_trend',
                'status_distribution': 'status_distribution',
                'request_volume': 'request_volume'
            }
            
            for chart_key, chart_path in chart_paths.items():
                if os.path.exists(chart_path):
                    with open(chart_path, 'rb') as f:
                        img = MIMEImage(f.read())
                        cid = cid_mapping.get(chart_key, chart_key)
                        img.add_header('Content-ID', f'<{cid}>')
                        img.add_header('Content-Disposition', 'inline', filename=os.path.basename(chart_path))
                        msg.attach(img)

        if attachments:
            for attachment_path in attachments:
                if os.path.exists(attachment_path):
                    with open(attachment_path, 'rb') as f:
                        part = MIMEBase('application', 'octet-stream')
                        part.set_payload(f.read())
                    encoders.encode_base64(part)
                    part.add_header(
                        'Content-Disposition',
                        f'attachment; filename={os.path.basename(attachment_path)}'
                    )
                    msg.attach(part)

        def _send() -> bool:
            if use_ssl:
                with smtplib.SMTP_SSL(smtp_server, smtp_port, timeout=timeout) as server:
                    server.login(sender, password)
                    server.sendmail(sender, recipients, msg.as_string())
            else:
                with smtplib.SMTP(smtp_server, smtp_port, timeout=timeout) as server:
                    server.ehlo()
                    if use_tls:
                        server.starttls()
                        server.ehlo()
                    server.login(sender, password)
                    server.sendmail(sender, recipients, msg.as_string())
            
            return True

        try:
            retry_with_exponential_backoff(_send)
            logger.info(f"邮件发送成功到: {', '.join(recipients)}")
            return True
            
        except smtplib.SMTPAuthenticationError as e:
            logger.error(f"SMTP 认证失败，请检查用户名和密码: {e}")
            return False
        except smtplib.SMTPConnectError as e:
            logger.error(f"无法连接到 SMTP 服务器 {smtp_server}:{smtp_port}: {e}")
            return False
        except TimeoutError as e:
            logger.error(f"SMTP 连接超时 ({timeout}秒): {e}")
            return False
        except smtplib.SMTPException as e:
            logger.error(f"SMTP 协议错误: {type(e).__name__}: {e}")
            return False
        except Exception as e:
            logger.exception(f"邮件发送时发生未知错误")
            return False


def main():
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout
    )

    parser = argparse.ArgumentParser(description='生成 Nginx 日志日报并发送邮件')
    parser.add_argument('-f', '--file', required=True, help='日志文件路径（原始日志或 JSON）')
    parser.add_argument('-j', '--json', action='store_true', help='输入文件是 JSON 格式')
    parser.add_argument('-o', '--output-dir', default='.', help='图表和报告输出目录')
    parser.add_argument('--html', action='store_true', help='生成 HTML 报告文件')
    parser.add_argument('--email', action='store_true', help='发送邮件报告')
    parser.add_argument('-v', '--verbose', action='store_true', help='详细输出模式')

    email_group = parser.add_argument_group('邮件配置')
    email_group.add_argument('--smtp-server', help='SMTP 服务器地址')
    email_group.add_argument('--smtp-port', type=int, default=587, help='SMTP 端口 (默认: 587)')
    email_group.add_argument('--sender', help='发件人邮箱')
    email_group.add_argument('--password', help='发件人密码/授权码 (优先使用环境变量 SMTP_PASSWORD)')
    email_group.add_argument('--recipients', nargs='+', help='收件人邮箱列表')

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    analyzer = LogAnalyzer()
    
    if args.json:
        logger.info(f"从 JSON 文件加载数据: {args.file}")
        analyzer.load_from_json(args.file)
    else:
        logger.info(f"从日志文件加载数据: {args.file}")
        analyzer.load_from_log_file(args.file)

    if analyzer.df is None or analyzer.df.empty:
        logger.error("没有有效的日志数据可分析")
        return

    report_generator = ReportGenerator(analyzer)

    logger.info("正在生成趋势图表...")
    chart_paths = report_generator.generate_trend_charts(args.output_dir)
    logger.info(f"已生成 {len(chart_paths)} 个图表")
    for name, path in chart_paths.items():
        logger.info(f"  - {name}: {path}")

    report_data = analyzer.get_daily_report()
    html_content = report_generator.generate_html_report(chart_paths, report_data)

    if args.html:
        html_path = os.path.join(args.output_dir, 'daily_report.html')
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        logger.info(f"HTML 报告已保存到: {html_path}")

    json_report_path = os.path.join(args.output_dir, 'daily_report.json')
    with open(json_report_path, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)
    logger.info(f"JSON 报告已保存到: {json_report_path}")

    if args.email:
        if not all([args.smtp_server, args.sender, args.recipients]):
            logger.warning("缺少邮件配置参数，跳过邮件发送")
            logger.warning("请提供 --smtp-server, --sender, 和 --recipients 参数")
            logger.warning("密码可通过 --password 或环境变量 SMTP_PASSWORD 提供")
        else:
            try:
                password = get_smtp_password(args.password)
            except ValueError as e:
                logger.error(str(e))
                return

            logger.info("正在发送邮件...")
            success = report_generator.send_email(
                smtp_server=args.smtp_server,
                smtp_port=args.smtp_port,
                sender=args.sender,
                password=password,
                recipients=args.recipients,
                html_content=html_content,
                chart_paths=chart_paths,
                attachments=[json_report_path]
            )
            if success:
                logger.info("邮件发送成功!")
            else:
                logger.error("邮件发送失败!")

    logger.info("=" * 60)
    logger.info("日报生成完成!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
