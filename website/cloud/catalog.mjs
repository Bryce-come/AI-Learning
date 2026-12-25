import {questions} from '../questions.mjs';
export const syllabus=Array.from(questions.values(),q=>[q.id,q.rev]);
