// The PDFs the site can show in its own viewer (pdf.html?doc=<id>) and offer for download, and the past exams.
export const DOCS = {
  notes: { title: 'MLR 570 Course Notes', file: 'reference/MLR570_Course_Notes.pdf', back: ['index.html', 'Course map'] },
  'f24-final': { title: 'Fall 2024 Final Exam', file: 'exams/MLR570_Fall2024_Final_Exam.pdf', back: ['exams.html', 'Past exams'] },
  'f24-final-sol': { title: 'Fall 2024 Final: Worked Solutions', file: 'exams/MLR570_Fall2024_Final_Worked_Solutions.pdf', back: ['exams.html', 'Past exams'] },
};

// questions -> the notes parts that cover them (null: not in the notes)
export const EXAMS = [
  {
    id: 'f24-final', term: 'Fall 2024', name: 'Final Exam', date: '17 Dec 2024', duration: '120 minutes', points: 188,
    exam: 'f24-final', solutions: 'f24-final-sol', solNote: 'Independent worked study reference, not an official marking scheme.',
    questions: [
      { q: 1, pts: 35, topic: 'Perceptron: updates, loss, closest-pair variant, separability', parts: ['3.1', '3.3'] },
      { q: 2, pts: 50, topic: 'Least squares, weighted least squares, variances, rank, MLE', parts: ['3.2', '1.2', '1.1'] },
      { q: 3, pts: 35, topic: 'Decision tree with information gain; accuracy, precision, recall, F1', parts: ['4.1', '2.3'] },
      { q: 4, pts: 28, topic: 'CNN output size and operation count as K grows', parts: ['5.1'] },
      { q: 5, pts: 40, topic: 'K-means and DBSCAN', parts: ['6.1'] },
    ],
  },
];
