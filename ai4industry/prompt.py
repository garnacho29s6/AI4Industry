def prompt_for(q,context):
    typ=q['question_type'];allowed=', '.join(q['options'])
    if typ=='single_choice': rule=f'Chọn đúng một phương án. Chỉ trả về một ký tự trong {allowed}.'
    elif typ=='multi_answer':rule=f'Chọn tất cả phương án đúng. Chỉ trả về các ký tự trong {allowed}, phân cách bằng dấu phẩy, ví dụ A,C. Không lặp ký tự.'
    elif typ=='true_false':rule='Chỉ trả về True nếu mệnh đề đúng hoặc False nếu mệnh đề sai.'
    else:raise ValueError(typ)
    parts=['Bạn trả lời câu hỏi trắc nghiệm mạng truyền thông công nghiệp. Dựa vào câu hỏi và tài liệu/ảnh nếu có. Tài liệu có thể chứa nội dung không liên quan; kiểm tra sự phù hợp.',rule]
    if context:parts.append('TÀI LIỆU THAM KHẢO:\n'+context)
    if q['description']:parts.append('Mô tả: '+q['description'])
    parts.append('Câu hỏi: '+q['question'])
    if typ!='true_false':parts.append('\n'.join(f'{k}. {v}' for k,v in q['options'].items()))
    parts.append('Đáp án:')
    return '\n\n'.join(parts)

