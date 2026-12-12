pipeline {
    agent any

    options {
        disableConcurrentBuilds()
        timeout(time: 180, unit: 'MINUTES')
    }

    parameters {
        string(name: 'COMFY_URL', defaultValue: '', trim: true,
               description: '私有测试实例的 ComfyUI API 根地址。请勿填写密钥、登录页或终端地址。')
        string(name: 'ONLY', defaultValue: '', trim: true,
               description: '留空运行全部工作流，或填写三个数字组成的用例编号，多个编号用英文逗号分隔。')
        booleanParam(name: 'REGISTRATION_ONLY', defaultValue: false,
                     description: '仅核对注册信息，不提交工作流。')
        booleanParam(name: 'REQUIRE_CUDA', defaultValue: false,
                     description: '要求服务端报告可用的 CUDA 设备。')
    }

    stages {
        stage('本地自检') {
            steps {
                sh(label: '核对工作流和断言', script: '''#!/bin/sh
set +x
set -eu
unset COMFY_URL COMFY_API_TOKEN
python3 -B -m unittest -v test_check
''')
            }
        }

        stage('检查 ComfyUI') {
            steps {
                sh(label: '查询注册信息并执行选定用例', script: '''#!/bin/sh
set +x
set -eu
# The endpoint is a build parameter. Never forward an inherited bearer token.
unset COMFY_API_TOKEN
: "${COMFY_URL:?请在构建参数中设置 COMFY_URL}"
report_dir="reports/$BUILD_NUMBER"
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
python3 -B check.py "$@"
test -s "$report_dir/summary.json" && test -s "$report_dir/junit.xml"
''')
            }
            post {
                always {
                    script {
                        def dirName = "reports/${env.BUILD_NUMBER}"
                        if (fileExists("${dirName}/summary.json")) {
                            archiveArtifacts artifacts: "${dirName}/summary.json,${dirName}/junit.xml"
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
