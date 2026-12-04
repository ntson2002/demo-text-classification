// Các lời gọi mẫu. Mỗi mẫu = nguyên request body gửi tới POST /v1/systemone.
// `group` để nhóm trên thanh bên, `note` giải thích mẫu này minh hoạ điều gì.

// 6 nhãn lớn của TREC (dùng chung cho các mẫu TREC), giống Lab4-DecisionModel-TREC.ipynb
const TREC_CRITERIA = {
  ABBR: "An abbreviation, or the expansion/meaning of an abbreviation (e.g. 'What does NASA stand for?')",
  DESC: "A description, definition, manner or reason (e.g. 'What is a virus?', 'Why is the sky blue?', 'How do bees make honey?')",
  ENTY: "An entity such as an animal, color, food, product, event, language, sport, substance, term or other thing",
  HUM: "A person, group of people, organization or title (e.g. 'Who invented the telephone?')",
  LOC: "A location such as a city, country, mountain, state or other place (e.g. 'Where is the Eiffel Tower?')",
  NUM: "A numeric value such as a date, count, distance, money, percentage, size, speed or temperature",
};
const TREC_INSTRUCTIONS = "What type of answer does this question expect?";

window.SAMPLES = [
  {
    group: "Cơ bản: từng loại câu hỏi",
    title: "noul — câu hỏi có/không",
    note: "Loại đơn giản nhất. Trả về một số `noul` (0..1) = xác suất câu trả lời là CÓ/đúng. State chỉ là một chuỗi.",
    body: {
      model: "jev-latest",
      state: "Shop giao hàng nhanh, đóng gói cẩn thận, nhưng áo hơi rộng so với size chart.",
      questions: {
        positive: {
          type: "noul",
          instructions: "Nhận xét này nhìn chung có tích cực không?",
        },
      },
    },
  },
  {
    group: "Cơ bản: từng loại câu hỏi",
    title: "choice — chọn một nhãn",
    note: "`criteria` là DICT {nhãn: mô tả}. Trả về `choice` (nhãn thắng), `confidence` và `probabilities` cho mọi nhãn.",
    body: {
      model: "jev-latest",
      state: "Mình bị trừ tiền 2 lần cho cùng một đơn hàng #A1029, nhờ shop kiểm tra giúp.",
      questions: {
        intent: {
          type: "choice",
          instructions: "Tin nhắn của khách thuộc nhóm yêu cầu nào?",
          criteria: {
            billing: "Thanh toán, hoá đơn, trừ tiền, hoàn tiền",
            shipping: "Giao hàng, vận chuyển, theo dõi đơn",
            account: "Tài khoản, đăng nhập, mật khẩu",
            product_info: "Hỏi thông tin sản phẩm, giá, tính năng",
          },
        },
      },
    },
  },
  {
    group: "Cơ bản: từng loại câu hỏi",
    title: "score — chấm điểm theo thang",
    note: "`criteria` là LIST, vị trí trong list = điểm (bắt đầu từ 0). `score` là trung bình có trọng số nên có thể lẻ, ví dụ 1.7.",
    body: {
      model: "jev-latest",
      state: "Đã 3 ngày rồi mà vẫn chưa ai trả lời!!! Dịch vụ kiểu gì vậy, tôi sẽ huỷ hết.",
      questions: {
        frustration: {
          type: "score",
          instructions: "Mức độ bực bội của khách",
          criteria: [
            "Bình thường, lịch sự",
            "Hơi khó chịu",
            "Bực bội rõ ràng",
            "Rất gay gắt, doạ rời bỏ",
          ],
        },
      },
    },
  },
  {
    group: "Nhiều câu hỏi trong một lần gọi",
    title: "Một tin nhắn, 3 loại câu hỏi",
    note: "Cùng một `customer_message`, hỏi đủ 3 loại trong một lần gọi: `choice` (nhóm yêu cầu), `noul` (có cần người thật?), `score` (mức bực bội).",
    body: {
      model: "jev-latest",
      state: {
        customer_message:
          "Tôi đã chuyển khoản 2 lần rồi mà vẫn chưa được kích hoạt, quá tệ, cho tôi gặp nhân viên ngay!",
      },
      questions: {
        intent: {
          type: "choice",
          instructions: "customer_message thuộc nhóm nào?",
          criteria: {
            billing: "Vấn đề thanh toán, hoá đơn, chuyển khoản",
            account: "Vấn đề tài khoản, đăng nhập, mật khẩu",
            product_info: "Hỏi thông tin sản phẩm, giá, tính năng",
          },
        },
        needs_human: {
          type: "noul",
          instructions: "customer_message có cần chuyển cho nhân viên hỗ trợ không?",
        },
        frustration: {
          type: "score",
          instructions: "Mức độ bực bội của khách trong customer_message",
          criteria: ["Bình thường, lịch sự", "Hơi khó chịu", "Rất bực bội, gay gắt"],
        },
      },
    },
  },
  {
    group: "Nhiều câu hỏi trong một lần gọi",
    title: "Phân luồng ticket CSKH (4 câu)",
    note: "Trộn cả 3 loại trong cùng request; mọi câu được trả lời song song, tính phí một lần cho phần state. Tên câu hỏi do mình tự đặt, `answers` trả về đúng các tên đó.",
    body: {
      model: "jev-latest",
      state: {
        question_a: "Giá gói zBusiness bao nhiêu tiền một tháng?",
        question_b: "Làm sao để đổi mật khẩu OA?",
        customer_message:
          "Tôi đã chuyển khoản 2 lần rồi mà vẫn chưa được kích hoạt, quá tệ, cho tôi gặp nhân viên ngay!",
      },
      questions: {
        equivalent: {
          type: "noul",
          instructions: "question_a và question_b có cùng ý định không?",
        },
        intent: {
          type: "choice",
          instructions: "customer_message thuộc nhóm nào?",
          criteria: {
            billing: "Vấn đề thanh toán, hoá đơn, chuyển khoản",
            account: "Vấn đề tài khoản, đăng nhập, mật khẩu",
            product_info: "Hỏi thông tin sản phẩm, giá, tính năng",
          },
        },
        needs_human: {
          type: "noul",
          instructions: "customer_message có cần chuyển cho nhân viên hỗ trợ không?",
        },
        frustration: {
          type: "score",
          instructions: "Mức độ bực bội của khách trong customer_message",
          criteria: ["Bình thường, lịch sự", "Hơi khó chịu", "Rất bực bội, gay gắt"],
        },
      },
    },
  },
  {
    group: "Nhiều câu hỏi trong một lần gọi",
    title: "Kiểm duyệt bình luận",
    note: "Một bình luận, nhiều tiêu chí kiểm duyệt độc lập. Thực tế thường đặt ngưỡng riêng cho từng câu.",
    body: {
      model: "jev-latest",
      state: "Inbox mình để nhận link tải phần mềm crack free 100%, cam kết không virus, chỉ 50k!!!",
      questions: {
        spam: { type: "noul", instructions: "Bình luận có phải spam/quảng cáo không?" },
        toxic: { type: "noul", instructions: "Bình luận có lời lẽ xúc phạm, thù ghét không?" },
        illegal: {
          type: "noul",
          instructions: "Bình luận có mời chào hàng hoá/dịch vụ vi phạm pháp luật hoặc bản quyền không?",
        },
        action: {
          type: "choice",
          instructions: "Moderator nên xử lý bình luận này thế nào?",
          criteria: {
            keep: "Giữ nguyên",
            hide: "Ẩn, chờ người kiểm tra",
            delete_ban: "Xoá và chặn người đăng",
          },
        },
      },
    },
  },
  {
    group: "Dạng state khác nhau",
    title: "State là JSON object — duyệt hoàn tiền",
    note: "State có thể là object có cấu trúc. Jev đọc các trường như dữ liệu, không cần chuyển thành văn xuôi.",
    body: {
      model: "jev-latest",
      state: {
        policy: "Hoàn tiền nếu yêu cầu trong vòng 7 ngày kể từ khi nhận hàng và sản phẩm chưa qua sử dụng.",
        order: {
          id: "A1029",
          item: "Tai nghe bluetooth",
          price_vnd: 890000,
          delivered_at: "2026-10-10",
          refund_requested_at: "2026-10-20",
          customer_note: "Mới mở hộp, chưa dùng, nhưng không hợp màu.",
        },
      },
      questions: {
        eligible: {
          type: "noul",
          instructions: "Theo policy, đơn hàng này có đủ điều kiện hoàn tiền không?",
        },
        reason: {
          type: "choice",
          instructions: "Lý do chính nếu KHÔNG đủ điều kiện",
          criteria: {
            too_late: "Quá thời hạn 7 ngày",
            used: "Sản phẩm đã qua sử dụng",
            none: "Đủ điều kiện, không có lý do từ chối",
          },
        },
      },
    },
  },
  {
    group: "Dạng state khác nhau",
    title: "State là list — tổng hợp nhiều review",
    note: "State là mảng. Câu hỏi có thể xét cả tập (có phần tử nào..., đa số...).",
    body: {
      model: "jev-latest",
      state: [
        "Pin trâu, dùng 2 ngày mới sạc.",
        "Giao hàng chậm hơn hẹn 5 ngày.",
        "Màn hình đẹp nhưng loa nhỏ.",
        "Shipper thái độ kém, hộp bị móp.",
        "Giá tốt so với cấu hình.",
      ],
      questions: {
        any_shipping_issue: {
          type: "noul",
          instructions: "Có review nào phàn nàn về giao hàng/vận chuyển không?",
        },
        overall: {
          type: "score",
          instructions: "Đánh giá chung của tập review về sản phẩm",
          criteria: ["Rất tệ", "Tệ", "Trung bình", "Tốt", "Rất tốt"],
        },
        main_complaint: {
          type: "choice",
          instructions: "Chủ đề phàn nàn nổi bật nhất",
          criteria: {
            battery: "Pin",
            display: "Màn hình",
            audio: "Âm thanh, loa",
            delivery: "Giao hàng, đóng gói",
            price: "Giá cả",
          },
        },
      },
    },
  },
  {
    group: "Bài toán thực tế",
    title: "Hai câu hỏi có tương đương?",
    note: "Cùng bài toán với `--equivalence` trong call_typesafe_jev_api.py. `noul` cũng nhận `criteria` {true, false} để định nghĩa rõ CÓ/KHÔNG nghĩa là gì.",
    body: {
      model: "jev-latest",
      state: {
        question_a: "Quên mật khẩu tài khoản thì làm sao lấy lại?",
        question_b: "Tôi không đăng nhập được vì không nhớ pass",
      },
      questions: {
        equivalent: {
          type: "noul",
          instructions:
            "question_a và question_b có cùng ý định, có thể trả lời bằng cùng một câu trả lời không?",
          criteria: {
            true: "Cùng ý định, dùng chung một câu trả lời được",
            false: "Khác ý định, cần câu trả lời khác nhau",
          },
        },
      },
    },
  },
  {
    group: "Bài toán thực tế",
    title: "Chấm bài tự luận theo rubric",
    note: "Score với rubric mô tả chi tiết từng mức. Mô tả càng rõ ràng, phân phối xác suất càng tập trung.",
    body: {
      model: "jev-latest",
      state: {
        question: "Giải thích vì sao trời có màu xanh.",
        answer:
          "Vì ánh sáng mặt trời bị tán xạ bởi các phân tử khí, ánh sáng bước sóng ngắn (xanh) bị tán xạ mạnh hơn nên ta thấy trời xanh.",
      },
      questions: {
        grade: {
          type: "score",
          instructions: "Chấm điểm câu trả lời",
          criteria: [
            "Sai hoặc không liên quan",
            "Có ý đúng nhưng thiếu cơ chế",
            "Đúng cơ chế tán xạ nhưng chưa nêu phụ thuộc bước sóng",
            "Đúng và đủ: tán xạ Rayleigh, bước sóng ngắn tán xạ mạnh hơn",
          ],
        },
        mentions_rayleigh_by_name: {
          type: "noul",
          instructions: "Câu trả lời có gọi đúng tên 'tán xạ Rayleigh' không?",
        },
      },
    },
  },
  {
    group: "Bài toán thực tế",
    title: "Agent chọn hành động (Doom)",
    note: "Rút gọn từ demo jev_doom: state là số liệu game, Jev chỉ chọn một hành động. Jev không sinh text, chỉ ra quyết định.",
    body: {
      model: "jev-latest",
      state: {
        health: 64,
        ammo: 18,
        enemies: [
          { type: "Demon", angle_deg: -2.5, distance: 310 },
          { type: "MarineChainsaw", angle_deg: 48, distance: 520 },
        ],
        note: "angle_deg dương = bên phải tâm ngắm; |angle_deg| < 4 là bắn trúng",
      },
      questions: {
        action: {
          type: "choice",
          instructions: "Hành động tốt nhất lúc này?",
          criteria: {
            attack: "Bắn",
            turn_left_small: "Quay trái 6 độ",
            turn_left_big: "Quay trái 30 độ",
            turn_right_small: "Quay phải 6 độ",
            turn_right_big: "Quay phải 30 độ",
          },
        },
        threat: {
          type: "score",
          instructions: "Mức độ nguy hiểm hiện tại",
          criteria: ["An toàn", "Có nguy cơ", "Nguy hiểm", "Sắp chết"],
        },
      },
    },
  },
  {
    group: "TREC: phân loại câu hỏi",
    title: "TREC 6 nhãn — câu HUM",
    note: "Bài toán của Lab1–Lab4: đoán loại câu trả lời mà câu hỏi cần. Không cần huấn luyện: `criteria` là 6 nhãn TREC kèm mô tả. Trên 500 câu test, jev-latest đạt 0.938 (BERT fine-tune: ~0.97, LinearSVC: ~0.89). Đáp án đúng: HUM.",
    body: {
      model: "jev-latest",
      state: "Who was the first man to fly across the Pacific Ocean ?",
      questions: {
        answer_type: { type: "choice", instructions: TREC_INSTRUCTIONS, criteria: TREC_CRITERIA },
      },
    },
  },
  {
    group: "TREC: phân loại câu hỏi",
    title: "TREC — câu \"What ...\" dễ nhầm (ENTY)",
    note: "Câu bắt đầu bằng \"What\" nhưng không hỏi định nghĩa mà hỏi một vật cụ thể (kim loại). Đáp án đúng: ENTY. Thử sửa `state` thành \"What is a metal ?\" để thấy chuyển sang DESC.",
    body: {
      model: "jev-latest",
      state: "What metal has the highest melting point ?",
      questions: {
        answer_type: { type: "choice", instructions: TREC_INSTRUCTIONS, criteria: TREC_CRITERIA },
      },
    },
  },
  {
    group: "TREC: phân loại câu hỏi",
    title: "TREC — viết tắt trá hình (ABBR)",
    note: "\"What is TMJ ?\" trông như hỏi định nghĩa (DESC), nhưng trong TREC đáp án đúng là ABBR vì TMJ là từ viết tắt. Đây là ca Jev đoán SAI: DESC ~0.75, ABBR ~0.24. Xem `probabilities` để thấy model phân vân. Thử thêm vào mô tả ABBR: \"or a question about an unknown acronym like 'What is TMJ?'\".",
    body: {
      model: "jev-latest",
      state: "What is TMJ ?",
      questions: {
        answer_type: { type: "choice", instructions: TREC_INSTRUCTIONS, criteria: TREC_CRITERIA },
      },
    },
  },
  {
    group: "TREC: phân loại câu hỏi",
    title: "TREC — nhãn không có mô tả",
    note: "Cùng câu với mẫu trước, nhưng `criteria` chỉ ghi tên nhãn, không mô tả. Model phải tự đoán ABBR/ENTY/... nghĩa là gì, so sánh `probabilities` với mẫu trước để thấy mô tả nhãn quan trọng thế nào (không có mô tả: ABBR chỉ còn ~0.07, so với ~0.24 khi có mô tả).",
    body: {
      model: "jev-latest",
      state: "What is TMJ ?",
      questions: {
        answer_type: {
          type: "choice",
          instructions: TREC_INSTRUCTIONS,
          criteria: { ABBR: "ABBR", DESC: "DESC", ENTY: "ENTY", HUM: "HUM", LOC: "LOC", NUM: "NUM" },
        },
      },
    },
  },
  {
    group: "TREC: phân loại câu hỏi",
    title: "TREC nhãn lớn + nhãn chi tiết (NUM)",
    note: "TREC còn có 50 nhãn chi tiết. Hai câu hỏi trong một lần gọi: `coarse` (6 nhãn lớn) và `num_fine` (loại số cụ thể). Đáp án đúng: NUM / date.",
    body: {
      model: "jev-latest",
      state: "When did Hawaii become a state ?",
      questions: {
        coarse: { type: "choice", instructions: TREC_INSTRUCTIONS, criteria: TREC_CRITERIA },
        num_fine: {
          type: "choice",
          instructions: "If the answer is a number, what kind of number is it?",
          criteria: {
            date: "A date or year",
            count: "A count of things",
            dist: "A distance, length, height or depth",
            money: "A price or amount of money",
            perc: "A percentage or fraction",
            period: "A duration or age",
            speed: "A speed",
            temp: "A temperature",
            weight: "A weight or mass",
            other: "Another kind of number (phone number, size, rank, ...)",
          },
        },
      },
    },
  },
  {
    group: "Lỗi thường gặp",
    title: "422: criteria của score là dict",
    note: "Sai phổ biến nhất: score cần LIST, đưa dict sẽ bị HTTP 422. Đổi `criteria` thành list rồi gửi lại để thấy khác biệt.",
    body: {
      model: "jev-latest",
      state: "Sản phẩm dùng tạm được.",
      questions: {
        quality: {
          type: "score",
          instructions: "Chất lượng theo nhận xét",
          criteria: { bad: "Tệ", ok: "Tạm", good: "Tốt" },
        },
      },
    },
  },
  {
    group: "Lỗi thường gặp",
    title: "Model không tồn tại",
    note: "Chỉ có `jev-latest` và `jev-preview` (GET /v1/models). Tên khác sẽ bị từ chối.",
    body: {
      model: "jev-ultra",
      state: "Xin chào",
      questions: { greeting: { type: "noul", instructions: "Đây có phải lời chào không?" } },
    },
  },
];
