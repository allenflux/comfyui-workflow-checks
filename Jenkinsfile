pipeline {
    agent any

    options {
        disableConcurrentBuilds()
        timeout(time: 180, unit: 'MINUTES')
    }

    parameters {
        string(name: 'COMFY_URL', defaultValue: '', trim: true,
               description: '私有测试实例的 ComfyUI API 根地址。请勿填写密钥、登录页或终端地址。')
        choice(name: 'TEST_MODE', choices: ['standard', 'facefusion_mix', 'oom_guard', 'negative', 'soak', 'vae', 'config_contract', 'heavy_video'],
               description: '默认执行常规冒烟。facefusion_mix 交替压测本地视频换脸与重模型/其他任务并检测 Pod 重启；oom_guard/heavy_video 等限空闲 CUDA 实例。')
        string(name: 'SOAK_ROUNDS', defaultValue: '6', trim: true,
               description: 'soak 和 vae 的轮数，1 至 100。vae 每轮 4 组，需要 ae.safetensors。')
        string(name: 'ONLY', defaultValue: '', trim: true,
               description: 'standard 模式下留空运行全部工作流，或填写三个数字组成的用例编号，多个编号用英文逗号分隔。')
        booleanParam(name: 'REGISTRATION_ONLY', defaultValue: false,
                     description: '仅核对注册信息，不提交工作流。')
        booleanParam(name: 'REQUIRE_CUDA', defaultValue: false,
                     description: 'standard 模式要求服务端报告可用的 CUDA 设备。其余模式始终要求 CUDA。')
        booleanParam(name: 'BUST_CACHE', defaultValue: true,
                     description: 'standard 模式运行前调用 /free 清理服务端执行缓存，避免命中 cached 跳过真执行。')
        booleanParam(name: 'RANDOM_IMAGES', defaultValue: true,
                     description: '为含图工作流动态生成随机纹理 PNG 并通过 /upload/image 注入，替代纯色 EmptyImage。')
        string(name: 'INVENTORY_FILE', defaultValue: '', trim: true,
               description: '当前镜像填写 inventories/deployment-170.json，核对 4,892 个节点 ID 及来源。旧 R3 使用 inventories/deployment-r3.json。')
        booleanParam(name: 'CHECK_EXTENSIONS', defaultValue: false,
                     description: 'standard 模式下额外巡检前端 /extensions 静态资源是否返回 200 且无外网 CDN 引用。')
    }

    stages {
        stage('本地自检') {
            steps {
                sh(label: '核对工作流和断言', script: '''#!/bin/sh
set +x
set -eu
unset COMFY_URL COMFY_API_TOKEN COMFY_COOKIE CF_ACCESS_CLIENT_ID CF_ACCESS_CLIENT_SECRET
python3 -B -m unittest -v test_check test_reliability
''')
            }
        }

        stage('检查 ComfyUI') {
            steps {
                sh(label: '查询注册信息并执行选定用例', script: '''#!/bin/sh
set +x
set -eu
# The endpoint is a build parameter. Never forward an inherited bearer token.
unset COMFY_API_TOKEN COMFY_COOKIE CF_ACCESS_CLIENT_ID CF_ACCESS_CLIENT_SECRET
: "${COMFY_URL:?请在构建参数中设置 COMFY_URL}"
report_dir="reports/$BUILD_NUMBER"
TEST_MODE="${TEST_MODE:-standard}"
case "$TEST_MODE" in
    standard)
        set -- --reports "$report_dir"
        if [ -n "$ONLY" ]; then
            set -- "$@" --only "$ONLY"
        fi
        if [ "$REGISTRATION_ONLY" = true ]; then
            set -- "$@" --registration-only
        fi
        if [ "$REQUIRE_CUDA" = true ]; then
            set -- "$@" --require-cuda
        fi
        if [ "${BUST_CACHE:-false}" = true ]; then
            set -- "$@" --bust-cache
        fi
        if [ "${RANDOM_IMAGES:-false}" = true ]; then
            set -- "$@" --random-images
        fi
        if [ -n "${INVENTORY_FILE:-}" ]; then
            set -- "$@" --inventory "$INVENTORY_FILE"
        fi
        if [ "${CHECK_EXTENSIONS:-false}" = true ]; then
            set -- "$@" --check-extensions
        fi
        python3 -B check.py "$@"
        ;;
    negative|soak|vae|oom_guard|config_contract|heavy_video|facefusion_mix)
        if [ -n "$ONLY" ] || [ "$REGISTRATION_ONLY" != false ]; then
            echo 'ONLY 和 REGISTRATION_ONLY 仅适用于 standard。未提交测试。' >&2
            exit 2
        fi
        case "$SOAK_ROUNDS" in
            [1-9]|[1-9][0-9]|100) ;;
            *) echo 'SOAK_ROUNDS 必须是 1 至 100 的整数。' >&2; exit 2 ;;
        esac
        set -- --mode "$TEST_MODE" --url "$COMFY_URL" --rounds "$SOAK_ROUNDS" --reports "$report_dir"
        if [ "$TEST_MODE" = soak ] && [ "${RANDOM_IMAGES:-false}" = true ]; then
            set -- "$@" --random-images
        fi
        python3 -B reliability.py "$@"
        test -s "$report_dir/metrics.json"
        ;;
    *) echo '未知的 TEST_MODE。未提交测试。' >&2; exit 2 ;;
esac
test -s "$report_dir/summary.json"
test -s "$report_dir/junit.xml"
''')
            }
            post {
                always {
                    script {
                        def dirName = "reports/${env.BUILD_NUMBER}"
                        for (String file : ['summary.json', 'junit.xml', 'metrics.json']) {
                            if (fileExists("${dirName}/${file}")) {
                                archiveArtifacts artifacts: "${dirName}/${file}"
                            }
                        }
                        if (fileExists("${dirName}/junit.xml")) {
                            junit testResults: "${dirName}/junit.xml"
                        }
                    }
                }
            }
        }
    }
}
